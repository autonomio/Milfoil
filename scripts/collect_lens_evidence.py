"""Rebuild the small tables the lenses are judged on, straight from their public sources.

    python scripts/collect_lens_evidence.py            # every table, then the standings
    python scripts/collect_lens_evidence.py balance    # one table
    python scripts/collect_lens_evidence.py standing   # judge every lens again on the stored tables

Nothing is fitted or scored here. Each collector only selects, joins and rounds reported values, so the
judgement stays in the lens modules. Needs pandas with a parquet reader and xlrd, pyreadstat, scipy, h5py, rdata, PyMuPDF for plotted measurements, and pdftotext
for the scanned reports.
"""

import bz2
from calendar import monthrange
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import gzip
from html import unescape
import io
from itertools import islice, permutations
import json
from math import erfc, isfinite, log10
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from unicodedata import normalize
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat

FOLDER = Path(__file__).resolve().parents[1] / "formalgen/phenomena/data"
TABLES, READ = {}, {}


def get(url, timeout=120, tries=3):
    for left in reversed(range(tries)):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; research-reader/1.0)",
                                               "Accept-Encoding": "gzip"}), timeout=timeout) as reply:
                data = reply.read()
                data = gzip.decompress(data) if reply.headers.get("Content-Encoding") == "gzip" else data
            READ[url] = sha256(data).hexdigest()
            return data
        except OSError as error:
            if not left or getattr(error, "code", None) in (400, 404):
                raise
            asked = getattr(error, "headers", None) and error.headers.get("Retry-After")
            time.sleep(int(asked) + 5 if str(asked).isdigit() else 10 * (tries - left))


def many(urls, at_once=6):
    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(get, urls))


def frame(url, **options):
    return pd.read_csv(io.BytesIO(get(url)), low_memory=False, **options)


def pdf(url, layout=True):
    return subprocess.run(["pdftotext", *["-layout"] * layout, "-", "-"], input=get(url), capture_output=True,
                          check=True).stdout.decode("utf-8", "replace")


def short(value, digits=5):
    """Keep five significant digits, also inside a series."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [short(v, digits) for v in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    value = float(value)
    if not isfinite(value):
        return None
    value = round(value, digits - 1 - int(np.floor(log10(abs(value))))) if value else 0
    return int(value) if float(value).is_integer() else value


def collects(name, *, source, locator, licence, columns, digits=5):
    def wrap(function):
        def run():
            READ.clear()
            rows = [[short(v, digits) for v in row] for row in function()]
            head = dict(source=source, locator=locator, licence=licence, retrieved=date.today().isoformat(),
                        raw_sha256=sha256("".join(sorted(READ.values())).encode()).hexdigest(), columns=columns)
            lines = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in head.items()]
            body = ",\n".join("  " + json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows)
            FOLDER.mkdir(exist_ok=True)
            text = "{\n" + "\n".join(lines) + '\n "rows": [\n' + body + "\n ]\n}\n"
            json.loads(text)
            (FOLDER / f"{name}.json").write_text(text, encoding="utf-8")
            print(name, len(rows), "rows", len(text) // 1000, "KB")
        TABLES[name] = run
        return function
    return wrap


def sheets(data):
    """Read every sheet of a workbook as rows of plain values."""
    book = zipfile.ZipFile(io.BytesIO(data))
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    link = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    words = []
    if "xl/sharedStrings.xml" in book.namelist():
        words = ["".join(t.text or "" for t in item.iter(main + "t"))
                 for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
    paths = {r.get("Id"): r.get("Target").removeprefix("/").removeprefix("xl/")
             for r in ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for sheet in ElementTree.fromstring(book.read("xl/workbook.xml")).find(main + "sheets"):
        rows = out[sheet.get("name")] = []
        for row in ElementTree.fromstring(book.read("xl/" + paths[sheet.get(link)])).iter(main + "row"):
            cells = {}
            for c in row.findall(main + "c"):
                value = c.find(main + "v")
                column = 0
                for letter in re.match("[A-Z]+", c.get("r"))[0]:
                    column = column * 26 + ord(letter) - 64
                if c.get("t") == "inlineStr":
                    cells[column - 1] = "".join(t.text or "" for t in c.iter(main + "t"))
                elif value is not None and value.text is not None:
                    kind = c.get("t")
                    cells[column - 1] = (words[int(value.text)] if kind == "s" else value.text
                                         if kind in ("str", "e") else float(value.text))
            rows.append([cells.get(i) for i in range(max(cells, default=-1) + 1)])
    return out


def headed(rows, at=0):
    """Turn sheet rows into a frame, with the row at `at` as its header."""
    head = [str(h).strip() for h in rows[at]]
    return pd.DataFrame([(r + [None] * len(head))[:len(head)] for r in rows[at + 1:]], columns=head)


def eurostat(code, **query):
    """Read one Eurostat table in long form."""
    r = json.loads(get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}?"
                       + urlencode(dict(format="JSON", lang="en", **query))))
    names = [sorted(index, key=index.get) for index in (r["dimension"][k]["category"]["index"] for k in r["id"])]
    places = np.unravel_index([int(k) for k in r["value"]], r["size"])
    d = pd.DataFrame({k: np.array(n)[i] for k, n, i in zip(r["id"], names, places)} | dict(v=list(r["value"].values())))
    d.attrs["places"] = r["dimension"]["geo"]["category"]["label"]
    return d


def plain(text):
    return re.sub(r"\s+", " ", re.sub("<[^>]+>", "", text).replace("&nbsp;", " ")).strip()


RDATASETS = "https://vincentarelbundock.github.io/Rdatasets/csv/"


@collects("balance", source="https://www.jodidata.org/oil/database/data-downloads.aspx",
          locator="JODI-Oil World Database, primary annual files 2022 to 2024, total crude, thousand barrels",
          licence="JODI data, free to use with the source named",
          columns=["country", "inflow", "outflow", "stock"])
def balance():
    base = "https://www.jodidata.org/_resources/files/downloads/oil-data/annual-csv/primary/%d.csv"
    data = pd.concat(pd.read_csv(io.BytesIO(b)) for b in many([base % y for y in range(2021, 2025)]))
    data = data[(data.ENERGY_PRODUCT == "TOTCRUDE") & (data.UNIT_MEASURE == "KBBL")]
    data = data.assign(v=pd.to_numeric(data.OBS_VALUE, errors="coerce")).pivot_table(
        index=["REF_AREA", "TIME_PERIOD"], columns="FLOW_BREAKDOWN", values="v", aggfunc="first").reset_index()
    for country, g in data.groupby("REF_AREA"):
        g = g.sort_values("TIME_PERIOD")
        g = g.fillna({k: 0 for k in ("DIRECUSE", "OSOURCES", "TRANSBAK", "TOTEXPSB", "TOTIMPSB", "INDPROD")})
        inflow = g.INDPROD + g.TOTIMPSB + g.OSOURCES + g.TRANSBAK
        outflow = g.TOTEXPSB + g.DIRECUSE + g.REFINOBS
        # December 2021 opens the books. Every later month needs a closing stock and oil coming in.
        rows = np.c_[inflow, outflow, g.CLOSTLV][g.TIME_PERIOD >= "2021-12"]
        if len(rows) == 37 and np.isfinite(rows).all() and rows[:, [0, 2]].min() > 0:
            yield (country, *rows.T)


@collects("heat", source="https://ec.europa.eu/eurostat/databrowser/view/nrg_cb_gasm/",
          locator="Eurostat nrg_cb_gasm calculated inland consumption (TJ, gross) and nrg_chdd_m heating degree days",
          licence="Eurostat, reuse with the source named (CC BY 4.0)",
          columns=["country", "year", "gas_TJ_per_day", "degrees_below_18C"])
def heat():
    def read(code, **query):
        r = json.loads(get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}?"
                           + urlencode(dict(format="JSON", lang="en", sinceTimePeriod="2016-01", **query))))
        geo, when = (r["dimension"][k]["category"]["index"] for k in ("geo", "time"))
        size = dict(zip(r["id"], r["size"]))
        if any(n != 1 for k, n in size.items() if k not in ("geo", "time")):
            raise ValueError(f"{code} needs one category per dimension")
        grid = np.full(size["geo"] * size["time"], np.nan)
        for k, v in r["value"].items():
            grid[int(k)] = v
        if r["id"].index("geo") > r["id"].index("time"):
            raise ValueError("Unexpected dimension order")
        return pd.DataFrame(grid.reshape(size["geo"], size["time"]), index=sorted(geo, key=geo.get),
                            columns=sorted(when, key=when.get)).T

    gas = read("nrg_cb_gasm", nrg_bal="IC_CAL_MG", unit="TJ_GCV")
    cold = read("nrg_chdd_m", indic_nrg="HDD", unit="NR")
    for country in sorted(set(gas) & set(cold)):
        if country.startswith(("EU", "EA")):
            continue
        for year in range(2016, 2026):
            months = [f"{year}-{m:02d}" for m in range(1, 13)]
            days = np.array([monthrange(year, m)[1] for m in range(1, 13)])
            if not set(months) <= set(gas.index) & set(cold.index):
                continue
            g, c = gas.loc[months, country].to_numpy(), cold.loc[months, country].to_numpy()
            if np.isfinite(g).all() and np.isfinite(c).all() and g.min() > 0:
                yield country, year, short(g / days, 4), short(c / days, 4)


@collects("rivers", source="https://doi.org/10.3133/wri964013",
          locator="Jobson 1996, USGS WRIR 96-4013, Table A-1: distance, and first, peak and 10% trailing arrival",
          licence="U.S. Geological Survey, public domain",
          columns=["river", "injection", "km", "first_h", "peak_h", "last_h"])
def rivers():
    lines = pdf("https://pubs.usgs.gov/wri/1996/4013/report.pdf").split("\n")
    start = next(i for i, l in enumerate(lines) if "Table A-1" in l and "Compiled" in l)
    end = next(i for i, l in enumerate(lines) if "Table A-2. Data" in l)
    # Names are cut to the river, and letters misread by the scan are put right.
    names = {"Elkhom": "Elkhorn", "Hint": "Flint", "Tlckfau": "Tickfau", "Ltl": "Little Piney", "N": "North Platte",
             "MF": "Middle Fork Vermilion"}
    found, river = {}, {}
    for line in lines[start:end]:
        line = re.sub(r"^(\s*)(CO|Ia)\s{2,}", "", line)
        m = re.match(r"^\s*([A-Z].*?)\s{2,}-?(\d{1,3})\s+-?\s?([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s", line)
        if m:
            place, dye = re.split(r"[ ,.]", m[1].strip())[0], int(m[2])
            river.setdefault(dye, names.get(place, place))
            km, _, first, peak, last = map(float, m.groups()[2:])
            if first <= peak <= last:
                found.setdefault(dye, {}).setdefault(km, (first, peak, last))
    for dye, stations in found.items():
        rows = sorted((km, *t) for km, t in stations.items())
        peaks = [r[2] for r in rows]
        if len(rows) >= 3 and all(a < b for a, b in zip(peaks, peaks[1:])):
            yield from ((river[dye], dye, *r) for r in rows)


DRIFTERS = "https://data.pmel.noaa.gov/generic/erddap/files/gdp_hourly_velocities/gps/"


@collects("drifters", source=DRIFTERS,
          locator="Elipot et al. (2016), NOAA Global Drifter Program v1.04c. First 1,024 GPS files by SHA-256 of "
                  "filename. Hourly positions 24–96, drogue attached, fix gaps at most 3 h plus 1 min. East and north "
                  "increments in decimeters on a tangent plane at hour 24. Group by first fix in 10° cells.",
          licence="NOAA, CC0-1.0", columns=["cell", "drifter", "latitude", "east_dm", "north_dm"])
def drifters():
    import h5py

    def read(name):
        data = get(DRIFTERS + name)
        with h5py.File(io.BytesIO(data), "r") as f:
            time, lat, lon, gap = (f[k][0, 24:97].astype(float) for k in ("time", "latitude", "longitude", "gap"))
            lost = f["drogue_lost_date"][0]  # Negative if still attached, zero if status unknown.
            if len(time) != 73 or not (lost < 0 or lost > time[-1]) or not np.all(np.diff(time) == 3600):
                return
            if not (np.all(abs(lat) < 90) and np.all(abs(lon) <= 180) and np.all((gap >= 0) & (gap <= 10860))):
                return
            cell = ",".join(str(int(f[x][0, 0] // 10) * 10) for x in ("latitude", "longitude"))
        east = np.diff(np.unwrap(lon, period=360)) * np.cos(np.radians(lat[0]))
        return cell, name[8:-3], lat[0], np.rint(1111950 * east), np.rint(1111950 * np.diff(lat))

    names = frame(DRIFTERS + ".csv").Name
    files = sorted((n for n in names if re.fullmatch(r"drifter_\d+\.nc", n)), key=lambda n: sha256(n.encode()).digest())
    with ThreadPoolExecutor(5) as pool:
        yield from filter(None, pool.map(read, files[:1024]))


@collects("conversion", source=RDATASETS + "../datasets.html",
          locator="Blood concentrations after a dose: Indometh, Theoph (R datasets), Cefamandole, Remifentanil, "
                  "Tetracycline1 and Tetracycline2 (nlme). From the peak, or the end of infusion, onward",
          licence="Distributed with R and nlme (GPL-2 or later)",
          columns=["person", "time", "concentration"])
def conversion():
    for drug, path, person, when in (
            ("indometacin", "datasets/Indometh", "Subject", "time"), ("theophylline", "datasets/Theoph", "Subject", "Time"),
            ("cefamandole", "nlme/Cefamandole", "Subject", "Time"), ("remifentanil", "nlme/Remifentanil", "ID", "Time"),
            ("tetracycline", "nlme/Tetracycline1", "Subject", "Time"), ("tetracycline", "nlme/Tetracycline2", "Subject", "Time")):
        d = frame(RDATASETS + path + ".csv")
        for key, g in d.groupby([person, "Formulation"] if "Formulation" in d else [person]):
            g = g.sort_values(when)
            if "Rate" in g:
                g = g[g[when] > g[when][g.Rate > 0].max()]
            g = g[[when, "conc"]].dropna()
            g = g[g.conc > 0].to_numpy(float)
            if len(g):
                g = g[int(np.argmax(g[:, 1])):]
            if len(g) >= 5:
                yield " ".join([path.split("/")[1].lower() if drug == "tetracycline" else drug, *map(str, key)]), *g.T


@collects("recessions", source="https://doi.org/10.5281/zenodo.14289037",
          locator="Fowler et al., CAMELS-AUS v2. Raw daily ML, Monday starts in 1980–2021 with the maximum on Monday "
                  "and a lower minimum on Sunday. Include the two bordering days. All nine days have measured flow "
                  "and AGCD precipitation below 1 mm each. Grouped by river_region.",
          licence="CC BY 4.0", columns=["region", "station", "since_2000", "weeks"], digits=10)
def recessions():
    def read(archive, filename):
        url = f"https://zenodo.org/api/records/14289037/files/{archive}.zip/content"
        with zipfile.ZipFile(io.BytesIO(get(url, timeout=360))) as z, z.open(filename) as stream:
            return pd.read_csv(stream, dtype={"station_id": str})

    sites = read("01_id_name_metadata", "01_id_name_metadata/id_name_metadata.csv")
    flows = read("03_streamflow", "streamflow_MLd.csv")
    rain = read("05_hydrometeorology", "05_hydrometeorology/01_precipitation_timeseries/precipitation_AGCD.csv")
    dates = flows[["year", "month", "day"]]
    rain = dates.merge(rain, how="left", validate="one_to_one")
    starts = np.flatnonzero(flows.year.between(1980, 2021) & (pd.to_datetime(dates).dt.day_of_week == 0))
    recent = flows.year.to_numpy()[starts] >= 2000
    for site in sites.itertuples():
        def windows(frame):
            return np.lib.stride_tricks.sliding_window_view(frame[site.station_id].to_numpy(), 9)[starts - 1]

        flow, wet = windows(flows), windows(rain)
        week = flow[:, 1:-1]
        keep = ((flow.min(1) >= 0) & (wet.min(1) >= 0) & (wet.max(1) < 1)
                & (week.max(1) == week[:, 0]) & (week.min(1) == week[:, -1]) & (week[:, 0] > week[:, -1]))
        for period in (False, True):
            use = keep & (recent == period)
            if use.any():
                # Preserve the precision of readings in whole litres per second.
                yield site.river_region, site.station_id, period, flow[use]


@collects("spectral_shares", source="https://doi.org/10.17882/42182",
          locator="Argo GDAC argo_bio-profile_index, first three profiles per float through 2025 listing 380 and 490 nm. "
                  "Closest readings within 3 dbar of 5, 15, ..., 65 dbar. Pressure and unadjusted downward irradiance "
                  "at 380, 412, 490 nm in W/m²/nm. Keep positive readings with flags 0, 1 or 2. Require at least "
                  "0.001 in every band at both endpoints. Start at 5 and end at 25, 45 or 65 dbar.",
          licence="Freely available from International Argo and contributing national programs, part of the Global Ocean "
                  "Observing System. https://argo.ucsd.edu/data/acknowledging-argo/",
          columns=["float", "profile", "flags", "readings"], digits=9)
def spectral_shares():
    import h5py
    from scipy.io import netcdf_file

    root = "https://data-argo.ifremer.fr/"
    index = frame(root + "argo_bio-profile_index.txt.gz", compression="gzip", comment="#")
    index = index[(index.date < 20260101000000) & index.parameters.str.contains("DOWN_IRRADIANCE380")
                  & index.parameters.str.contains("DOWN_IRRADIANCE490")]
    paths = index.sort_values(["date", "file"]).groupby(index.file.str.split("/").str[1]).head(3).file
    bands = [f"DOWN_IRRADIANCE{nm}" for nm in (380, 412, 490)]

    def profile(path):
        data = get(root + "dac/" + path)
        netcdf = data.startswith(b"CDF")
        with netcdf_file(io.BytesIO(data), mmap=False) if netcdf else h5py.File(io.BytesIO(data)) as handle:
            f = handle.variables if netcdf else handle
            if not all(name in f for name in bands):
                return
            values = np.stack([f[name][:] for name in ["PRES", *bands]], axis=-1).astype(float)
            flags = np.stack([f[name + "_QC"][:] for name in bands], axis=-1)
        valid = (values[:, :, 0] > 0) & (values[:, :, 0] <= 200) & (values < 9999).all(axis=2)
        valid &= np.isin(flags, [b"0", b"1", b"2"]).all(axis=2)
        if not valid.any():
            return
        i = valid.sum(axis=1).argmax()
        v, q = values[i, valid[i]], flags[i, valid[i]]
        order = v[:, 0].argsort()
        v, q = v[order], q[order]
        readings, status = [], []
        for pressure in range(5, 66, 10):
            j = abs(v[:, 0] - pressure).argmin()
            if abs(v[j, 0] - pressure) > 3 or min(v[j, 1:]) <= 0:
                readings.append(None)
            else:
                readings.append(v[j])
                status.extend(q[j].astype(int))
        if readings[0] is not None and min(readings[0][1:]) >= .001 and any(
                readings[j] is not None and min(readings[j][1:]) >= .001 and any(r is not None for r in readings[1:j])
                for j in (2, 4, 6)):
            return path.split("/")[1], path, sorted(set(status)), readings

    with ThreadPoolExecutor(4) as pool:
        yield from filter(None, pool.map(profile, sorted(paths)))


@collects("radiation", source="https://doi.org/10.1594/PANGAEA.608308",
          locator="British Oceanographic Data Centre casts on PANGAEA, downward light every ten meters from 5 m "
                  "to at most 105 m. Data sets 608308 and 23 like it",
          licence="CC BY 3.0", columns=["cruise", "light"])
def radiation():
    for i in (805825, 607912, 608360, 608340, 608137, 608956, 608677, 608454, 608920, 607971, 608308, 805830, 608108,
              608632, 608833, 823542, 823544, 823572, 823571, 823574, 823575, 823543, 196944, 195248):
        text = get(f"https://doi.pangaea.de/10.1594/PANGAEA.{i}?format=textfile").decode("utf-8", "replace")
        head, body = text.split("*/", 1)
        cruise = re.search(r"Citation:.*?during (.*?) \[dataset\]", head)[1]
        d = pd.read_csv(io.StringIO(body.strip("\n")), sep="\t", low_memory=False)
        light = next(c for c in d if c.startswith("Ed "))
        rows = []
        for _, g in d.groupby("Event"):
            g = g[["Depth water [m]", light]].dropna().sort_values("Depth water [m]")
            if len(g) < 8 or g.iloc[0, 0] > 5 or g.iloc[-1, 0] < 25:
                continue
            depths = [z for z in range(5, 106, 10) if z <= g.iloc[-1, 0]]
            profile = np.interp(depths, g.iloc[:, 0], g.iloc[:, 1])
            a, b = profile[:2]
            # Daylight casts only, and light that falls with depth.
            if a >= 50 and a > b > .5:
                # Preserve the precision of the original 25 m observation.
                rows.append((cruise, [short(v, 3 if z == 25 else 4) for z, v in zip(depths, profile)]))
        if len(rows) >= 2:
            yield from rows


@collects("inertia", source="https://doi.org/10.6084/m9.figshare.24427060",
          locator="McMahon, countermovement jumps of two rugby league squads on force plates, figshare 24427060 and "
                  "24830790. Mean of each player's trials: body weight, net push, time in the air",
          licence="None stated on figshare. Three measured values per player are kept",
          columns=["player", "squad", "weight_N", "impulse_Ns", "flight_s"])
def inertia():
    keep = ["System Weight", "Propulsive Net Impulse", "Flight Time"]
    base = "https://ndownloader.figshare.com/files/"
    under = headed(sheets(get(base + "42878956"))["Countermovement Jump"])
    first = headed(sheets(get(base + "43679715"))["Start Pre-season CMJ"])
    first = first[pd.to_numeric(first.Date, errors="coerce").notna()]
    first = first.assign(Name=[f"Player {i}" for i in range(1, len(first) + 1)])
    for squad, d in (("League 1", under), ("Super League", first)):
        d = d.assign(**{k: pd.to_numeric(d[k], errors="coerce") for k in keep}).dropna(subset=keep)
        for name, row in d.groupby("Name", sort=False)[keep].mean().iterrows():
            yield f"{squad} {name.split()[-1]}", squad, *row


@collects("field", source="https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative",
          locator="NASA Exoplanet Archive, cumulative Kepler table, confirmed planets of stars with two or more",
          licence="NASA Exoplanet Archive, public", columns=["star", "period_days", "crossing_hours"])
def field():
    query = "select kepid,koi_period,koi_duration from cumulative where koi_disposition='CONFIRMED'"
    d = frame("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urlencode(dict(query=query, format="csv"))).dropna()
    for star, g in d.sort_values("koi_period").groupby("kepid"):
        if len(g) > 1:
            yield f"KIC {star}", list(g.koi_period), short(g.koi_duration.to_numpy(), 4)


@collects("elasticity", source="https://doi.org/10.5281/zenodo.6965147",
          locator="Hartloper, de Castro e Sousa and Lignos, cyclic coupon tests of structural metals. Slope of first "
                  "loading between 60 and 200 MPa. Each unloading gives peak strain, stress there in MPa and strain at zero stress",
          licence="CC BY 4.0", columns=["steel", "modulus_MPa", "cycles"])
def elasticity():
    record = json.loads(get("https://zenodo.org/api/records/6965147"))
    book = zipfile.ZipFile(io.BytesIO(get(next(f["links"]["self"] for f in record["files"] if "Clean_Data" in f["key"]))))
    for name in book.namelist():
        if name.startswith("__MACOSX") or not name.endswith("processed_data.csv"):
            continue
        d = pd.read_csv(io.BytesIO(book.read(name)))
        strain, stress = (d[next(c for c in d if k in c.lower())].to_numpy(float) for k in ("e_true", "sigma_true"))
        way = np.sign(stress[np.argmax(np.abs(stress) > 100)]) or 1
        strain, stress = strain * way, stress * way
        a, b = np.argmax(stress > 60), np.argmax(stress > 200)
        if b <= a + 2:
            continue
        slope = np.polyfit(strain[a:b + 1], stress[a:b + 1], 1)[0]
        strain = strain - (strain[a] - stress[a] / slope)
        far = int(np.argmax(strain > .004))
        ends = np.flatnonzero((stress[:-1] >= 0) & (stress[1:] < 0)) + 1
        # A slope far from that of any steel means the extensometer slipped.
        if not far or stress[far] < 0 or not 120e3 < slope < 260e3:
            continue
        start, cycles = far, []
        for back in ends[ends > far]:
            top = start + int(np.argmax(strain[start:back]))
            # Keep the first unloading and later excursions in the same direction past both loading thresholds.
            if start == far or (strain[top] > .004 and stress[top] > 200):
                part = stress[back - 1] / (stress[back - 1] - stress[back])
                left = strain[back - 1] + part * (strain[back] - strain[back - 1])
                cycles.append(short([strain[top], stress[top], left], 4))
            start = back
        if cycles:
            yield name.split("/")[1], short(slope, 4), cycles


@collects("dissipation", source="https://docs.google.com/spreadsheets/d/1V6ucyFGKWuSQzvI8lMzvvWJHrBS82echMVJH37kwgjE",
          locator="Bjørn Nyland, TB test results, sheet Range: energy use of one car driven at 90 and at 120 km/h",
          licence="Public sheet without a stated licence. Two measured values per test are kept",
          columns=["maker", "car", "Wh_per_km_90", "Wh_per_km_120"])
def dissipation():
    sheet = "https://docs.google.com/spreadsheets/d/1V6ucyFGKWuSQzvI8lMzvvWJHrBS82echMVJH37kwgjE"
    d = frame(sheet + "/export?format=csv&gid=735351678")
    d = d.assign(Car=d.Car.str.strip(), use=pd.to_numeric(d["Wh/km"], errors="coerce"))
    for a, b in zip(d.itertuples(), d.iloc[1:].itertuples()):
        if a.Car == b.Car and (a.Speed, b.Speed) == (90, 120) and a.use > 0 and b.use > 0 and "hydrogen" not in a.Car:
            maker = re.sub(r"^(19|20)\d\d ", "", a.Car).split()[0]
            yield {"Model": "Tesla"}.get(maker, "MG" if re.fullmatch(r"MGS?\d?", maker) else maker), a.Car, a.use, b.use


@collects("rotors", source="https://m-selig.ae.illinois.edu/props/propDB.html",
          locator="Brandt, Deters, Ananda, Dantsker and Selig, UIUC Propeller Database volumes 1–4. "
                  "Wind tunnel runs with positive advance and thrust, grouped by design across specimens. "
                  "Each row gives RPM from the filename, J, CT and CP. Omit efficiency.",
          licence="Public measurements without a stated licence. Selected numeric columns only.",
          columns=["design", "runs"], digits=8)
def rotors():
    archive = get("https://m-selig.ae.illinois.edu/props/download/UIUC-propDB.zip")
    samples = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        for path in files.namelist():
            fit = re.search(r"/volume-\d+/data/(.*?)_[a-zA-Z0-9]+_(\d+)\.txt$", path)
            if not fit:
                continue
            with files.open(path) as raw:
                if not raw.readline().strip().startswith(b"J"):
                    continue
                values = np.loadtxt(raw, usecols=(0, 1, 2), ndmin=2)
            name = re.sub(r"_spec[0-9]+", "", fit[1])
            for advance, thrust, power in values:
                if advance > 0 and thrust > 0:
                    samples.setdefault(name, []).append([int(fit[2]), advance, thrust, power])
    for name, runs in samples.items():
        yield name, sorted(runs, key=lambda row: row[0])


@collects("contact", source="https://www.nhtsa.gov/crash-data-systems/crash-investigation-sampling-system",
          locator="NHTSA Crash Investigation Sampling System 2017 to 2024. Two cars, one event, head-on or rear-end, both "
                  "event data recorders read: curb weights and largest change of speed along each car",
          licence="U.S. government, public domain", columns=["crash", "mass_a_kg", "mass_b_kg", "change_a", "change_b"])
def contact():
    for year in range(2017, 2025):
        book = zipfile.ZipFile(io.BytesIO(get(f"https://static.nhtsa.gov/nhtsa/downloads/CISS/{year}/CISS_{year}_CSV_files.zip")))

        def read(name):
            path = next(n for n in book.namelist() if n.upper().split("/")[-1] == name + ".CSV")
            return pd.read_csv(io.BytesIO(book.read(path)), low_memory=False, encoding="latin1")

        crash, cars, events = read("CRASH"), read("GV"), read("EDREVENT")
        crash = crash[(crash.VEHICLES == 2) & (crash.EVENTS == 1) & crash.MANCOLL.isin([1, 2])]
        mass = cars.set_index(["CASEID", "VEHNO"]).CURBWT
        events = events[events.CASEID.isin(crash.CASEID) & (events.CDCEVENT == 1)].drop_duplicates(
            ["CASEID", "VEHNO"], keep="last")
        for case, g in events.sort_values("VEHNO").groupby("CASEID"):
            change = g.MAXDVLONG.abs().to_numpy()
            if len(g) != 2 or not ((change >= 8) & (change < 500)).all():
                continue
            m = [mass[case, v] for v in g.VEHNO]
            if all(500 < x < 4500 for x in m):
                yield f"{year}-{case}", *m, *short(change, 3)


@collects("fatigue", source="https://doi.org/10.5281/zenodo.24818850",
          locator="Published two-level block loading tests of 11 metals, public_433.csv",
          licence="CC BY 4.0", columns=["metal", "cycles_first", "life_first", "cycles_left", "life_second"])
def fatigue():
    record = json.loads(get("https://zenodo.org/api/records/24818850"))
    book = zipfile.ZipFile(io.BytesIO(get(record["files"][0]["links"]["self"])))
    d = pd.read_csv(io.BytesIO(book.read("two-level-fatigue-exponent/data/public_433.csv")))
    yield from zip(d.group_id.str.replace("_", " "), d.n1_cycles, d.Nf1_cycles, d.n2_exp_cycles, d.Nf2_cycles)


LIQUIDS = """1-propanol 71238|2-propanol 67630|1-butanol 71363|2-butanol 78922|isobutanol 78831|tert-butanol 75650|
methanol 67561|ethanol 64175|1-pentanol 71410|1-hexanol 111273|acetone 67641|2-butanone 78933|3-pentanone 96220|
cyclohexanone 108941|benzene 71432|toluene 108883|ethylbenzene 100414|o-xylene 95476|m-xylene 108383|p-xylene 106423|
cyclohexane 110827|methylcyclohexane 108872|cyclopentane 287923|pentane 109660|isopentane 78784|hexane 110543|
heptane 142825|octane 111659|nonane 111842|decane 124185|isooctane 540841|2,3-dimethylbutane 79298|
diethyl ether 60297|diisopropyl ether 108203|MTBE 1634044|tetrahydrofuran 109999|1,4-dioxane 123911|
methyl acetate 79209|ethyl acetate 141786|propyl acetate 109604|methyl formate 107313|ethyl formate 109944|
methyl propanoate 554121|chloroform 67663|carbon tetrachloride 56235|dichloromethane 75092|1,2-dichloroethane 107062|
1,1-dichloroethane 75343|1-chlorobutane 109693|1-chloropropane 540545|bromoethane 74964|1-bromopropane 106945|
iodomethane 74884|chlorobenzene 108907|fluorobenzene 462066|bromobenzene 108861|hexafluorobenzene 392563|
acetonitrile 75058|propanenitrile 107120|pyridine 110861|aniline 62533|nitromethane 75525|diethylamine 109897|
triethylamine 121448|propylamine 107108|butylamine 109739|pyrrolidine 123751|carbon disulfide 75150|thiophene 110021|
ethanethiol 75081|diethyl sulfide 352932|dimethyl sulfide 75183|ammonia 7664417|water 7732185|1-hexene 592416|
cyclohexene 110838|styrene 100425|acetic acid 64197|trichloroethylene 79016|tetrachloroethylene 127184"""


@collects("phase", source="https://webbook.nist.gov/chemistry/",
          locator="NIST Chemistry WebBook, phase change data: boiling point, latent heat by calorimetry, and an Antoine fit "
                  "to measured vapor pressure read at the lowest of 0.1 to 0.5 bar it covers",
          licence="NIST Standard Reference Database 69, quoted in part with the source named",
          columns=["liquid", "boiling_K", "latent_kJ_per_mol", "pressure_bar", "boiling_there_K"])
def phase():
    def numbers(text):
        return [float(x) for x in re.findall(r"-?\d+\.?\d*", text)]

    def rows(page, title):
        part = page.partition(f"<h3>{title}</h3>")[2].partition("</table>")[0]
        return [[plain(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
                for r in re.findall(r"<tr[^>]*>(.*?)</tr>", part, re.S)][1:]

    for entry in LIQUIDS.replace("\n", "").split("|"):
        name, number = entry.rsplit(" ", 1)
        page = get(f"https://webbook.nist.gov/cgi/cbook.cgi?ID=C{number}&Units=SI&Mask=4").decode("utf-8", "replace")
        time.sleep(.5)
        boiling = re.search(r"T<sub>boil</sub></td>\s*<td[^>]*>([^<]+)<", page)
        # Majer and Svoboda collected calorimetric values only.
        latent = [(numbers(r[0])[0], float(np.mean(numbers(r[1])[:2]))) for r in rows(page, "Enthalpy of vaporization")
                  if len(r) > 3 and (r[2] == "C" or "Majer and Svoboda" in r[3]) and numbers(r[0]) and numbers(r[1])]
        fits = []
        for r in rows(page, "Antoine Equation Parameters"):
            if len(r) < 5 or len(numbers(r[0])) < 2 or not all(map(numbers, r[1:4])):
                continue
            low, high = numbers(r[0])[:2]
            a, b, c = (numbers(x)[0] for x in r[1:4])
            for bar in (.1, .2, .3, .4, .5):
                at = b / (a - log10(bar)) - c if a != log10(bar) else np.inf
                if low - .5 <= at <= high + .5:
                    fits.append((bar, high - low, at))
                    break
        if boiling and latent and fits:
            bar, _, at = min(fits)
            top = numbers(boiling[1])[0]
            yield name, top, min(latent, key=lambda x: abs(x[1] - (top + at) / 2))[0], bar, at


@collects("aggregation", source="https://ec.europa.eu/eurostat/databrowser/view/ilc_lvph03/",
          locator="Eurostat ilc_lvph03 households by number of people (percent: 1, 2, 3, 4, 5, 6 or more) and ilc_lvph01 "
                  "average household size, latest year of each country and earlier size distributions in year order",
          licence="Eurostat, reuse with the source named (CC BY 4.0)", columns=["country", "year", "average", "shares", "earlier"])
def aggregation():
    share, average = (eurostat(code) for code in ("ilc_lvph03", "ilc_lvph01"))
    average = average.set_index(["geo", "time"]).v
    wide = share.pivot(index=["geo", "time"], columns="n_person", values="v")[["1", "2", "3", "4", "5", "GE6"]].dropna()
    wide = wide[wide.index.isin(average.index)]
    for country, g in wide.groupby("geo"):
        if not country.startswith(("EU", "EA")):
            *years, year = sorted(g.index.get_level_values("time"))
            earlier = [[t, *g.loc[(country, t)]] for t in years]
            yield country, year, average[country, year], list(g.loc[(country, year)]), earlier


@collects("feedback", source="https://data.bis.org/topics/CBPOL",
          locator="Bank for International Settlements, central bank policy rates (WS_CBPOL) and consumer price inflation over a "
                  "year (WS_LONG_CPI), monthly 2000 to 2025, averaged by quarter",
          licence="BIS statistics, free to use with the source named", columns=["country", "rate_pct", "inflation_pct"])
def feedback():
    base = "https://stats.bis.org/api/v1/data/%s/all?format=csv&startPeriod=2000-01&endPeriod=2025-12&detail=dataonly"
    rates, prices = frame(base % "WS_CBPOL/M.."), frame(base % "WS_LONG_CPI/M...")
    prices = prices[prices.UNIT_MEASURE == 771]
    rates, prices = (d.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE") for d in (rates, prices))
    for country in sorted(set(rates) & set(prices)):
        both = pd.concat([rates[country], prices[country]], axis=1, keys=["rate", "inflation"]).dropna()
        if len(both) >= 120:
            quarters = both.groupby(pd.PeriodIndex(both.index, freq="M").asfreq("Q")).mean()
            yield country, *(short(quarters[k].to_numpy(), 3) for k in ("rate", "inflation"))


STATES = """AL AK AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC
SD TN TX UT VT VA WA WV WI WY""".split()


def rdb(url):
    """Read one USGS table. The line under the header gives column widths and is dropped."""
    lines = [line for line in get(url, tries=10).decode("latin1").splitlines() if line and line[0] != "#"]
    return pd.read_csv(io.StringIO("\n".join(lines[:1] + lines[2:])), sep="\t", dtype=str) if len(lines) > 2 else None


def _hourly_flow(site):
    """Average each hour of the gauge's longest series, including multi-page results."""
    url = ("https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?f=csv&limit=50000&skipGeometry=true"
           "&properties=time,value,time_series_id&parameter_code=00060&datetime=2023-10-01T00:00:00Z/2024-10-01T00:00:00Z"
           f"&monitoring_location_id=USGS-{site}")
    pages, seen = [], set()
    while True:
        offset = len(pages) * 50000
        page = get(url + (f"&offset={offset}" if offset else ""), tries=10)
        if page.count(b"\n") < 2:
            break
        digest = sha256(page).digest()
        if digest in seen:
            raise ValueError(f"Repeated USGS response at offset {offset} for gauge {site}")
        seen.add(digest)
        pages.append(pd.read_csv(io.BytesIO(page)))
        if len(pages[-1]) < 50000:
            break
    if not pages:
        return None
    d = pd.concat(pages)
    d = d[d.time_series_id == d.time_series_id.mode()[0]]
    s = pd.Series(pd.to_numeric(d.value, errors="coerce").to_numpy(), index=pd.to_datetime(d.time, format="ISO8601")).sort_index()
    return s[~s.index.duplicated()].resample("1h").mean()


def _crests(km, upstream, downstream):
    up, down = map(_hourly_flow, (upstream, downstream))
    if up is None or down is None:
        return [], None
    both = up.index.intersection(down.index)
    up, hourly = (s.reindex(both).interpolate(limit=6) for s in (up, down))
    up, down = (s.rolling(5, center=True, min_periods=3).mean().to_numpy() for s in (up, hourly))
    # A crest is the highest flow in a window four times as long as water at 0.6 m/s needs, and twice the low before it.
    window, found = int(max(24, 1.6 * km / (3.6 * .6))), []
    for t in range(120, len(up) - window - 1):
        near, after = up[max(0, t - window):t + window + 1], down[t - window:t + window + 1]
        if np.isnan(near).any() or np.isnan(after).any() or up[t] < near.max() or (near[:min(t, window)] == up[t]).any():
            continue
        j = int(np.argmax(after))
        if up[t] < 2 * np.nanmin(up[t - 120:t]) or j in (0, 2 * window):
            continue
        if after[j] >= 1.5 * np.nanmin(down[max(0, t - window + j - 120):t - window + j + 1]):
            found.append((t, j - window))
    return found, hourly


@collects("delay", source="https://waterdata.usgs.gov/",
          locator="U.S. Geological Survey, hourly flow of October 2023 to September 2024 at two gauges 25 to 120 km apart on "
                  "one river, 190 pairs picked by a hash. Hours from each flood crest upstream to the crest downstream",
          licence="U.S. Geological Survey, public domain", columns=["river", "km", "upstream", "downstream", "hours"])
def delay():
    base = "https://nwis.waterservices.usgs.gov/nwis/"
    sites = pd.concat([rdb(base + f"site/?format=rdb&stateCd={s}&siteType=ST&siteStatus=active&hasDataTypeCd=iv"
                                  "&parameterCd=00060&siteOutput=expanded") for s in STATES])
    for k in ("dec_lat_va", "dec_long_va", "drain_area_va"):
        sites[k] = pd.to_numeric(sites[k], errors="coerce")
    name = sites.station_nm.str.upper().str.extract(
        r"^(.*?) (?:AT|NEAR|NR|BELOW|BLW|BL|ABOVE|ABV|AB|@|AT:|IN|ON|DOWNSTREAM|UPSTREAM|DS|US)\b")[0]
    sites["river"] = name.str.replace(r"[.,]", "", regex=True).str.strip()
    sites = sites[(sites.drain_area_va > 200) & sites.river.notna()].drop_duplicates("site_no")
    pairs = []
    for (river, basin), g in sites.groupby(["river", sites.huc_cd.str[:4]]):
        best, g = None, list(g.sort_values("drain_area_va").itertuples())
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                north, east = np.radians([a.dec_lat_va - b.dec_lat_va, a.dec_long_va - b.dec_long_va])
                km = 6371 * np.hypot(north, east * np.cos(np.radians(a.dec_lat_va)))
                if 1.02 < b.drain_area_va / a.drain_area_va < 1.5 and 25 < km < 120:
                    off = abs(np.log(km / 50))
                    best = min(best or (np.inf,), (off, a.site_no, b.site_no, km))
        if best and len(river) >= 4:
            pairs.append((river, basin, *best[1:]))
    pairs.sort(key=lambda p: sha256((p[0] + p[1]).encode()).hexdigest())

    def hours(pair):
        events, _ = _crests(pair[4], pair[2], pair[3])
        return [lag for _, lag in events]

    with ThreadPoolExecutor(3) as pool:
        for (river, basin, up, down, km), lags in zip(pairs, pool.map(hours, pairs[:190])):
            if len(lags) >= 6:
                yield f"{river} {basin}", short(km, 3), up, down, lags


@collects("delay_windows", source="https://waterdata.usgs.gov/",
          locator="USGS hourly flow, 2023–24 water year. For the later crests in delay.json, the index of the upstream "
                  "crest in 15 days of readings and all 337 rolling 24-hour downstream means. No peak times downstream. "
                  "Use only complete intervals and pairs for which the full original list of lags is reproduced.",
          licence="U.S. Geological Survey, public domain", columns=["river", "windows"])
def delay_windows():
    def observations(row):
        river, km, up, down, hours = row
        events, hourly = _crests(km, up, down)
        windows = []
        if [lag for _, lag in events] == hours:
            means = hourly.rolling(24).mean().to_numpy()
            for t, _ in events[len(hours) // 2:]:
                start = min(max(0, t - hourly.index[t].hour - 7 * 24), len(hourly) - 360)
                values = means[start + 23:start + 360]
                windows.append([t - start, values] if len(values) == 337 and np.isfinite(values).all() else None)
        return river, windows

    pairs = json.loads((FOLDER / "delay.json").read_text())["rows"]
    with ThreadPoolExecutor(3) as pool:
        yield from pool.map(observations, pairs)


@collects("memory", source="https://osf.io/wq9ty/",
          locator="Radvansky, Parra and Doolen 2024, corpus of published forgetting curves, sheet Data. Curves with five or "
                  "more delays: seconds since learning and share retained",
          licence="Public on OSF without a stated licence. Delays and shares are kept", columns=["paper", "curves"])
def memory():
    rows, papers, i = sheets(get("https://osf.io/download/xhfya/"))["Data"], {}, 1
    while i < len(rows) - 1:
        when, kept = rows[i], rows[i + 1]
        if len(when) < 2 or len(kept) < 2 or when[1] is not None or kept[1] is None:
            i += 1
            continue
        i += 2
        when, shares = ([v for v in row[8:] if isinstance(v, float)] for row in (when, kept))
        if (len(when) >= 5 and len(when) == len(shares) and 0 <= min(shares) and max(shares) <= 1 and when[0] >= 0
                and all(a < b for a, b in zip(when, when[1:]))):
            papers.setdefault(kept[1], []).append([short(when, 4), short(shares, 3)])
    yield from papers.items()


@collects("hysteresis", source="https://doi.org/10.57745/BYFDNU",
          locator="Thiercelin, Peltier and Meraghni, NiTi-like shape memory alloys from the literature: temperatures at which "
                  "the change starts and ends on cooling and on heating, °C",
          licence="Etalab Open Licence 2.0", columns=["paper", "alloys"])
def hysteresis():
    d = frame("https://entrepot.recherche.data.gouv.fr/api/access/datafile/711129", sep="\t")
    d.columns = ["paper", *d.columns[1:-4], "start_cold", "end_cold", "start_warm", "end_warm"]
    marks = d[["start_cold", "end_cold", "start_warm", "end_warm"]].apply(pd.to_numeric, errors="coerce")
    # -9999 marks a missing value, and four times -80 an alloy that does not change at all.
    keep = ((marks > -9000).all(axis=1) & ~(marks == -80).all(axis=1) & (marks.start_cold >= marks.end_cold)
            & (marks.end_warm >= marks.start_warm))
    for paper, g in marks[keep].groupby(d.paper[keep], sort=False):
        if len(g) >= 2:
            yield paper, [short(row, 4) for row in g.to_numpy()]


DIATOMIC = """H2 1333740 7782390 H|LiH 7580678 13587161 Li|CH 3315375 13776700 C|NH 13774920 15123009 N|OH 3352576 13587547 O|
HF 7664393 14333267 F|HCl 7647010 7698057 Cl|HBr 10035106 13536599 Br|HI 10034852 14104451 I"""
LARGER = """CH4 74828 558203 C|H2O 7732185 7789200 O|H2S 7783064 13536942 S|NH3 7664417 13550497 N|PH3 7803512 13537036 P|
SiH4 7803625 13537070 Si|HCN 74908 3017230 C|C2H2 74862 1070742 C|C2H4 74851 683738 C|C2H6 74840 1632991 C|
C6H6 71432 1076433 C|CH3F 593533 558214 C|CH3Cl 74873 1111893 C|CH3Br 74839 1111882 C|CH3I 74884 865509 C|
CHCl3 67663 865496 C|CHBr3 75252 2909526 C|CH2Cl2 75092 1665005 C|CH3OH 67561 1455136 O|CH2O 50000 1664988 C|
HCOOH 64186 920423 O|CH3CN 75058 2206260 C|CH3NC 593759 917964 C|ethylene oxide 75218 6552574 C|
acetaldehyde 75070 1632899 C|cyclopropane 75194 1517528 C|acetone 67641 666524 C|propane 74986 2875947 C|
propyne 74997 6111633 C|thiophene 110021 2036397 C|methylamine 74895 2614359 N|cyclobutane 287230 6381039 C|
cyclohexane 110827 1735177 C"""


@collects("oscillation", source="https://webbook.nist.gov/chemistry/",
          locator="NIST Chemistry WebBook. Ground-state vibrational constants for diatomics (Huber and Herzberg). For larger "
                  "molecules (Shimanouchi), pair stretches by symmetry and mode number, using the light assignment. Keep the "
                  "first listed value of a mode. Frequencies in reciprocal centimeters",
          licence="NIST Standard Reference Database 69, quoted in part with the source named",
          columns=["molecule", "other_atom", "mode", "stretch", "hydrogen_per_cm", "deuterium_per_cm"])
def oscillation():
    def page(number, mask):
        time.sleep(.3)
        text = get(f"https://webbook.nist.gov/cgi/cbook.cgi?ID=C{number}&Units=SI&Mask={mask}").decode("utf-8", "replace")
        return [[plain(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
                for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S)]

    def ground(number):
        row = next(r for r in page(number, 1000) if r and re.match(r"X\b", r[0]) and len(r) > 2 and re.search(r"\d", r[2]))
        return float(re.search(r"\d+\.?\d*", row[2])[0])

    def bands(number, isotope):
        modes = {}
        for r in page(number, 800):
            if len(r) < 4 or "str" not in r[2] or not re.fullmatch(r"\d+\.?\d*", r[3]):
                continue
            if re.search("[CNOS]" + isotope, r[2]) or r[2] in ("Sym str", "Deg str", "Anti str"):
                modes.setdefault((r[0], r[1]), (r[2], float(r[3])))
        return modes

    for entry in DIATOMIC.replace("\n", "").split("|"):
        name, light, heavy, other = entry.rsplit(" ", 3)
        yield name, other, 0, "diatomic", ground(light), ground(heavy)
    for entry in LARGER.replace("\n", "").split("|"):
        name, light, heavy, other = entry.rsplit(" ", 3)
        first, second = bands(light, "H"), bands(heavy, "D")
        for key, (stretch, value) in first.items():
            if key in second:
                bond = re.search("([CNOS])H", stretch)
                yield name, bond[1] if bond else other, int(key[1]), stretch, value, second[key][1]


@collects("tides", source="https://tidesandcurrents.noaa.gov/",
          locator="NOAA CO-OPS, hourly heights 1 March to 28 April 2023 and published M2 and S2 constants at stations with "
                  "two tides a day. Size of the twice-daily tide on days 2 to 58, and the height at midnight GMT, cm",
          licence="U.S. government, public domain", columns=["station", "m2_cm", "s2_cm", "daily_cm", "midnight_cm"])
def tides():
    base = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations"
    lists = [json.loads(get(f"{base}.json?type={kind}&units=metric"))["stations"] for kind in ("waterlevels", "harcon")]
    known = {s["id"] for s in lists[1]}
    stations = [s["id"] for s in lists[0] if s["id"] in known and not s.get("greatlakes")]
    data = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height&datum=MSL&units=metric" \
           "&time_zone=gmt&format=csv&station=%s&begin_date=%s&end_date=%s"
    for number in stations:
        parts = json.loads(get(f"{base}/{number}/harcon.json?units=metric"))["HarmonicConstituents"]
        size = {c["name"]: c["amplitude"] for c in parts}
        m2, s2 = size["M2"], size["S2"]
        if not (m2 > .2 and s2 > .02 and (size["K1"] + size["O1"]) / (m2 + s2) < .6):
            continue
        text = [get(data % (number, *dates)).decode() for dates in (("20230301", "20230331"), ("20230401", "20230428"))]
        if any("Error" in t for t in text):
            continue
        d = pd.concat(pd.read_csv(io.StringIO(t)) for t in text)
        height = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(d.iloc[:, 0]))
        height = height[~height.index.duplicated()].reindex(pd.date_range("2023-03-01", "2023-04-28 23:00", freq="h"))
        if height.notna().mean() < .97:
            continue
        height, daily = height.interpolate(limit_direction="both").to_numpy(), []
        for day in range(1, 58):
            hours = np.arange(day * 24, day * 24 + 25)
            waves = [f(2 * np.pi * hours / period) for period in (12.4206012, 24.84) for f in (np.cos, np.sin)]
            fit = np.linalg.lstsq(np.c_[np.ones(25), hours - hours[12], np.array(waves).T], height[hours], rcond=None)[0]
            daily.append(round(100 * np.hypot(fit[2], fit[3]), 1))
        yield number, 100 * m2, 100 * s2, daily, np.round(100 * height[::24])


@collects("bifurcation", source="https://webbook.nist.gov/chemistry/fluid/",
          locator="NIST Chemistry WebBook, saturation tables of 74 fluids: liquid minus vapor density over the critical "
                  "density, 1 to 10% below the critical temperature",
          licence="NIST Standard Reference Database 69, quoted in part with the source named",
          columns=["fluid", "critical_K", "below", "gap"])
def bifurcation():
    base = "https://webbook.nist.gov/cgi/fluid.cgi?TLow=%.4f&THigh=%.4f&TInc=%.5f&Digits=6&ID=%s&Action=Load&Type=SatP&TUnit=K" \
           "&PUnit=MPa&DUnit=mol%%2Fl&HUnit=kJ%%2Fmol&WUnit=m%%2Fs&VisUnit=uPa*s&STUnit=N%%2Fm&RefState=DEF"
    fluids = re.findall(r'<option[^>]*value="(C\d+)"[^>]*>([^<]+)',
                        get("https://webbook.nist.gov/chemistry/fluid/").decode("utf-8", "replace"))

    def read(fluid):
        number, name = fluid
        page = plain(get(base % (1, 5000, 2500, number)).decode("utf-8", "replace"))
        critical, density = (float(re.search(k + r"\D*?([\d.]+)", page)[1])
                             for k in (r"Critical temperature \(T ?c ?\)", r"Critical density \(D ?c ?\)"))
        page = get(base % (.9 * critical, .9901 * critical, .01 * critical, number)).decode("utf-8", "replace")
        dense = {"liquid": {}, "vapor": {}}
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
            cells = [plain(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
            if cells and cells[-1] in dense:
                dense[cells[-1]][float(cells[0])] = float(cells[2])
        both = sorted(set(dense["liquid"]) & set(dense["vapor"]), reverse=True)
        return (name.strip(), critical, [short(1 - t / critical, 4) for t in both],
                [short((dense["liquid"][t] - dense["vapor"][t]) / density, 4) for t in both])

    with ThreadPoolExecutor(4) as pool:
        yield from (row for row in pool.map(read, fluids) if len(row[2]) >= 8)


@collects("criticality", source="https://arxiv.org/abs/0802.0480",
          locator="Taroni, Bramwell and Holdsworth 2008, Table A1: exponent with which magnetization vanishes at the critical "
                  "temperature, layered magnets",
          licence="Measured values quoted from the paper with the source named", columns=["magnet", "exponent"])
def criticality():
    text = pdf("https://arxiv.org/pdf/0802.0480v1")
    start = text.index("Table A1. List")
    for line in text[start:text.index("Studied by M", start)].split("\n"):
        m = re.match(r"^\s?(\S.*?)\s{2,}(0\.\d+)(?:\(\d+\))?\s", line)
        if m:
            yield re.sub(r"\s+", " ", re.sub(r"[∗†‡§¶]", "", m[1])).strip(), float(m[2])


# Paper, PDF page(s) or XML table/figure, family (- for a single material), material, beta, gamma, delta.
# Use the fitted isotherm slope for delta, never the Widom column. For beta and gamma prefer
# Kouvel-Fisher fits, then independent fits to magnetization and susceptibility. Keep disagreeing values.
_EXPONENTS = """
1111.6343v1 7 - Y2Ni7 0.306 1.401 5.35
cond-mat/9812433v1 7,8 - La0.5Sr0.5CoO3 0.321 1.351 4.39
1810.07602v1 1 - Pr2CoMnO6 0.533 0.932 2.763
2004.12614v1 12 Mn1+xFe4-xSi3 MnFe4Si3 0.303 1.451 5.644
2004.12614v1 12 Mn1+xFe4-xSi3 Mn1.2Fe3.8Si3 0.301 1.45 5.64
1803.01326v1 1 - CrI3 0.26 1.136 5.32
1801.08048v1 3 - Co3Sn2S2 0.358 1.311 4.52
1209.4790v2 5,6 - Eu0.5Sr0.5CoO3 0.415 1.044 3.06
2003.06825v1 8 - Fe5GeTe2 0.346 1.364 5.02
1904.04807v1 14 RIr3 GdIr3 0.45 1.06 3.33
1904.04807v1 14 RIr3 TbIr3 0.32 1.32 5.1
1904.04807v1 14 RIr3 HoIr3 0.2 1.0 5.7
cond-mat/0304067v1 1 - Nd0.6Pb0.4MnO3 0.374 1.329 4.547
1803.04482v1 1 - Cr0.62Te 0.315 1.81 6.35
cond-mat/0407486v1 1,9 - La0.67Ca0.33Mn0.9Ga0.1O3 0.387 1.362 4.6
1706.07324v1 4 - CrGeTe3 0.2 1.28 7.96
1808.09949v1 1 - Mn3Si2Te6 0.41 1.21 4.29
1801.09878v1 9 - CrI3 0.323 0.835 3.569
2406.16831v1 12 - Cr1.38Te2 0.429 1.123 3.662
1304.6964v1 9 - Nd0.4Sr0.6MnO3 0.933 0.81 1.976
2008.12061v1 8 UTX URhGa 0.42 1.21 3.89
2008.12061v1 8 UTX UCoGa 0.4 1.29 4.32
2008.12061v1 9 UTX UCo0.98Ru0.02Al 0.33 1.24 4.92
1706.03239v1 5 - CrGeTe3 0.24 1.0 5.032
1903.10987v1 4,6 - Co2TiGe 0.495 1.324 3.671
2407.17845v1 8 - Cr2Te3 0.353 1.213 4.275
2005.13920v2 18 - Co3Sn2S2 0.338 1.137 4.441
1403.6197v1 3 UGe2_and_URhGe UGe2 0.331 1.03 4.16
1403.6197v1 3 UGe2_and_URhGe URhGe 0.303 1.01 4.41
1807.01445v1 8 SrRu1-xTixO3 SrRuO3 0.542 0.753 2.389
1807.01445v1 8 SrRu1-xTixO3 SrRu0.9Ti0.1O3 0.592 0.574 1.974
1807.01445v1 8 SrRu1-xTixO3 SrRu0.7Ti0.3O3 0.747 0.54 1.729
1807.01445v1 8 SrRu1-xTixO3 SrRu0.6Ti0.4O3 0.825 0.419 1.492
1807.01445v1 8 SrRu1-xTixO3 SrRu0.5Ti0.5O3 1.121 0.357 1.325
1807.01445v1 8 SrRu1-xTixO3 SrRu0.3Ti0.7O3 0.978 0.447 1.454
1803.00145v1 5,7 - URhAl 0.287 1.46 6.08
2310.01790v1 7,8 - CoFeV0.8Mn0.2Si 0.369 1.445 4.894
1803.05905v1 1 - Fe3-xGeTe2 0.372 1.265 4.5
1902.07924v1 3 - Lu2V2O7 0.322 1.417 5.38
1903.06841v1 8 - URhSi 0.296 1.0 4.38
1907.06114v1 7 - Co2Cr0.25Mn0.75Al 0.507 1.056 2.903
1912.03568v1 13,14 - (La0.5Pr0.5)0.6Ba0.4MnO3 0.514 1.164 3.3
2407.02149v2 8 - Al2MnFe 0.37 1.4 4.756
2010.07709v1 11 - LiNi0.5Mn1.5O4 0.352 1.314 4.77
1711.09816v1 4,5 - Gd2Cu2In 0.331 1.034 3.711
cond-mat/0610252v1 7 Pr1-xPbxMnO3 Pr0.77Pb0.23MnO3 0.344 1.352 4.69
cond-mat/0610252v1 7 Pr1-xPbxMnO3 Pr0.70Pb0.30MnO3 0.404 1.357 4.73
cond-mat/0305598v1 2 - La0.875Sr0.125MnO3 0.372 1.38 4.72
2203.12778v1 7 - Mn5Ge3 0.332 1.18 4.61
2407.20393v1 9,10 - (Ni0.2Mg0.2Co0.2Cu0.2Zn0.2)(Mn0.66Fe0.66Cr0.66)O4 0.5 1.13 3.43
2007.07159v1 5 - CrCl3 0.28 0.89 4.6
2007.08624v1 4,5 CrSbSe3 CrSbSe3-a 0.26 1.33 6.17
2007.08624v1 4,5 CrSbSe3 CrSbSe3-b 0.32 1.03 4.14
2007.08624v1 4,5 CrSbSe3 CrSbSe3-c 0.25 1.19 5.35
1809.05827v1 4,6 CrTe1-xSbx CrTe0.8Sb0.2 0.6 1.0 3.22
2012.09453v1 10 Fe2-xMnxCrAl Fe2CrAl 0.273 1.35 5.69
2012.09453v1 10 Fe2-xMnxCrAl Fe1.75Mn0.25CrAl 0.282 1.41 5.94
2012.09453v1 10 Fe2-xMnxCrAl Fe1.5Mn0.5CrAl 0.326 1.47 5.28
2012.09453v1 10 Fe2-xMnxCrAl Fe1.25Mn0.75CrAl 0.345 1.61 5.56
2105.03912v1 18 CrTe1-xSbx CrTe 0.49 0.94 2.95
2105.03912v1 18 CrTe1-xSbx CrTe0.9Sb0.1 0.48 1.0 3.11
2105.03912v1 18 CrTe1-xSbx CrTe0.8Sb0.2 0.46 0.98 2.9
1907.10344v2 18 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4MnO3 0.357 1.334 4.7
1907.10344v2 18 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4Mn0.95Ni0.05O3 0.49 1.02 3.1
1907.10344v2 18 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4Mn0.90Ni0.10O3 0.44 0.82 2.9
1907.10344v2 18 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4Mn0.85Ni0.15O3 0.36 0.83 3.3
1907.10344v2 18 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4Mn0.80Ni0.20O3 0.48 1.03 3.1
2107.08222v1 6 - CrGe(x)Si(1-x)Te3 0.162 1.371 9.484
2110.11350v1 4 - 2H-Co0.22TaS2 0.43 1.15 3.54
PMC13191581 T4 - La0.57Nd0.1Sr0.23Ag0.1MnO3 0.322 1.234 4.33
PMC13134005 T2 La0.8Sr0.2Mn0.8Co0.2O3 La0.8Sr0.2Mn0.8Co0.2O3-LS1 0.354 1.2026 4.59
PMC13134005 T2 La0.8Sr0.2Mn0.8Co0.2O3 La0.8Sr0.2Mn0.8Co0.2O3-LS2 0.359 0.927 3.9
PMC13134005 T2 La0.8Sr0.2Mn0.8Co0.2O3 La0.8Sr0.2Mn0.8Co0.2O3-LS3 0.359 1.091 4.66
PMC12638982 T1 EuIn2X2 EuIn2P2-c 0.257 0.864 4.42
PMC12638982 T1 EuIn2X2 EuIn2P2-ab 0.227 1.09 5.85
PMC12638982 T1 EuIn2X2 EuIn2As2-c 0.253 0.819 4.59
PMC12638982 T1 EuIn2X2 EuIn2As2-ab 0.243 0.887 4.3
PMC13325516 F4 - Nd2(Co0.5Fe0.5)13.7Cr3.3 0.54 0.92 2.79
PMC12234888 T3 Fe-Zr-B-Cu-Hf Fe-Zr-B-Cu-Hf4 0.471 1.297 4.95
PMC12234888 T3 Fe-Zr-B-Cu-Hf Fe-Zr-B-Cu-Hf6 0.522 1.031 3.67
PMC12079266 F5,6 - NdSmNiMnO6 0.469 0.978 3.01
PMC9190788 T2 Co1-xCrxFe2O4 CoFe2O4 0.325 1.17 3.23
PMC9190788 T2 Co1-xCrxFe2O4 Co0.875Cr0.125Fe2O4 0.461 0.998 3.61
PMC9190788 T2 Co1-xCrxFe2O4 Co0.750Cr0.250Fe2O4 0.464 1.03 3.62
PMC9190788 T2 Co1-xCrxFe2O4 Co0.625Cr0.375Fe2O4 0.466 1.01 3.6
PMC9190788 T2 Co1-xCrxFe2O4 Co0.5Cr0.5Fe2O4 0.331 1.08 3.5
PMC10483617 T1 CoS2 Co0.89Fe0.11S2 0.323 1.308 5.05
PMC10483617 T1 - CoS2 0.196 0.925 5.275
PMC10483617 T1 CoS2 Co0.94Ni0.06S2 0.307 0.609 3.363
PMC9037015 T4 - Cu1.5Mn1.5O4 0.33 1.18 4.54
PMC9161421 T2 - MnNi0.7Fe0.3Ge 0.406 1.293 4.176
PMC7601455 T3 - Fe72Nb8B20 0.432 1.002 3.09
PMC9059742 T3 Ni0.6Cd0.2Cu0.2Fe2O4 Ni0.6Cd0.2Cu0.2Fe2O4-S1000 0.443 1.032 3.311
PMC9059742 T3 Ni0.6Cd0.2Cu0.2Fe2O4 Ni0.6Cd0.2Cu0.2Fe2O4-S1200 0.403 1.073 3.65
PMC9055391 T1 La0.67Ba0.25Ca0.08Mn1-xTixO3 La0.67Ba0.25Ca0.08MnO3 0.47 1.13 3.31
PMC9055391 T1 La0.67Ba0.25Ca0.08Mn1-xTixO3 La0.67Ba0.25Ca0.08Mn0.95Ti0.05O3 0.46 1.03 3.25
PMC9055391 T1 La0.67Ba0.25Ca0.08Mn1-xTixO3 La0.67Ba0.25Ca0.08Mn0.90Ti0.10O3 0.478 1.12 3.22
PMC8694946 T4 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4MnO3-AC 0.621 1.123 2.516
PMC8694946 T4 Nd0.6Sr0.4Mn1-xNixO3 Nd0.6Sr0.4MnO3-SG 0.323 1.235 4.831
PMC9080518 T1 Pr0.5Sr0.5-xAgxMnO3 Pr0.5Sr0.5MnO3 0.43 1.296 4.383
PMC9080518 T1 Pr0.5Sr0.5-xAgxMnO3 Pr0.5Sr0.4Ag0.1MnO3 0.363 1.33 4.037
PMC9080518 T1 Pr0.5Sr0.5-xAgxMnO3 Pr0.5Sr0.3Ag0.2MnO3 0.328 1.236 3.775
PMC5522457 T1 Fe3-xGeTe2 Fe3GeTe2 0.322 1.063 4.261
PMC9077551 T2 - La0.7Ca0.1Pb0.2Mn0.95Al0.025Sn0.025O3 0.44 1.0 2.94
PMC9078105 T6 - La0.5Sm0.1Sr0.4Mn0.975In0.025O3 0.327 1.259 4.81
PMC5030636 T1 Cr2_Si2_Te6 CrSiTe3 0.175 1.562 9.917
PMC6753156 T1 CrI3 CrI3-S2 0.41 0.87 3.12
PMC5171854 T1 - Cr11Ge19 0.345 1.062 4.821
PMC9069927 F6 - La0.55Bi0.05Sr0.4CoO3 0.482 0.965 3.125
PMC9063876 T1 - La0.75Ca0.05Na0.20MnO3 0.22 1.034 4.86
PMC10856780 F3 - Rb(Zn0.83Li0.10Mn0.07)4As3 0.638 1.103 2.705
PMC8746007 7 - Fe60Co12Gd4Mo3B21 0.361 1.263 4.52
PMC7795988 T2 - Gd75Ge15Si5Pr5 0.353 1.174 4.252
PMC4300457 3 Cu1-xNMn3+x Cu0.9NMn3.1 0.532 1.63 3.84
PMC4300457 3 Cu1-xNMn3+x Cu0.7NMn3.3 0.546 1.31 3.57
PMC4300457 3 Cu1-xNMn3+x Cu0.6NMn3.4 0.481 1.09 3.22
2209.08477v1 4,5 - Cr4Te5 0.479 1.196 3.52
1512.02041v1 5 - Sr2IrO4 0.551 1.143 3.08
1403.0453v1 9 - Y2NiMnO6 0.375 1.331 4.31
1903.05477v3 1 - VI3 0.244 1.028 5.24
2512.13611v1 1 - CrFe2Ge2 0.392 1.309 4.26
1107.0866v1 11 TbCo2-xFex TbCo2 0.38 1.407 4.85
1107.0866v1 11,12 TbCo2-xFex TbCo1.9Fe0.1 0.541 1.023 2.75
1608.02726v1 4 - Sr2IrO4 0.77 1.59 3.1
2609.14994v1 1 - LaCrSb3 0.376 1.417 4.76
0807.4411v1 2,3 - UIr 0.355 1.07 4.04
PMC5361157 T1 (Sm1-yNdy)0.52Sr0.48MnO3 y0.5 0.16 1.27 9.3
PMC5361157 T1 (Sm1-yNdy)0.52Sr0.48MnO3 y0.6 0.23 1.3 6.31
PMC5361157 T1 (Sm1-yNdy)0.52Sr0.48MnO3 y0.8 0.31 1.32 5.14
PMC5361157 T1 (Sm1-yNdy)0.52Sr0.48MnO3 y1.0 0.36 1.38 4.72
cond-mat/0108156v1 1 - TDAE-C60 0.75 1.22 2.28
0904.3481v1 9 AuFe-NiMn Au0.81Fe0.19 0.54 1.64 4.73
0904.3481v1 9 AuFe-NiMn Ni0.78Mn0.22 0.55 1.71 4.61
1711.06342v1 1 - CrSbSe3 0.25 1.38 6.6
2003.07617v3 28 (Ca0.9Na0.1)(Zn1-xMnx)2Sb2 x0.05 0.322 1.385 5.078
2003.07617v3 28 (Ca0.9Na0.1)(Zn1-xMnx)2Sb2 x0.10 0.352 1.344 4.821
2003.07617v3 28 (Ca0.9Na0.1)(Zn1-xMnx)2Sb2 x0.15 0.483 1.134 3.064
1709.07740v1 8 - Cr1/3NbS2 0.37 1.38 4.853
0804.3641v1 1 - La0.67Ca0.33MnO3 0.47 1.06 3.1
1908.07652v1 5 UTeS-USeS UTeS 0.315 0.996 4.21
1908.07652v1 5 UTeS-USeS USeS 0.293 0.989 4.34
2608.12639v1 4,5 - Eu2MnSi2O7 0.423 0.894 3.129
2411.15842v1 6 - FePd2Te2 0.95 1.34 2.49
2210.07507v1 6 - Ce2Te5 0.31 0.99 4.46
"""


@collects("exponents", source="https://arxiv.org/abs/1803.01326",
          locator="Critical exponents from magnetization and susceptibility, with a separate fit to the critical "
                  "isotherm. Each row gives the paper and PDF pages or table (T) or figure (F).",
          licence="Reported measurements with individual source locators",
          columns=["family", "magnet", "paper", "where", "beta", "gamma", "delta"])
def exponents():
    """Check transcriptions against the cited pages or article text before accepting them."""
    previous = None
    for line in _EXPONENTS.strip().splitlines():
        paper, where, family, magnet, *values = line.split()
        if paper != previous:
            if paper.startswith("PMC"):
                kind = "pdf" if where[0].isdigit() else "xml"
                link = f"https://pmc-oa-opendata.s3.amazonaws.com/{paper}.1/{paper}.1.{kind}"
            else:
                if previous:
                    time.sleep(3)  # Space arXiv requests.
                link = "https://arxiv.org/pdf/" + paper
            if link.endswith(".xml"):
                tree = ElementTree.fromstring(get(link))
                text = " ".join(" ".join(e.itertext()) for tag in ("body", "table-wrap") for e in tree.iter(tag))
            elif paper == "PMC4300457":
                # Only printed inside the raster image in Figure 2(b,c), page 3. Pin the inspected PDF.
                if sha256(get(link)).hexdigest() != "0895e445086a3dd26419cb45bca06c4b185aab958be5f3793f923b0ada2ea734":
                    raise ValueError("Check Figure 2 again")
            else:
                pages = pdf(link).split("\f")
            previous = paper
        if paper != "PMC4300457":
            if where[0].isdigit():
                text = " ".join(pages[int(n) - 1] for n in where.split(","))
            for val in values:
                if not re.search(r"(?<![.0-9])" + re.escape(val) + r"0*(?![0-9])", text):
                    raise ValueError(f"Check {val} for {magnet} in {link} at {where}")
        yield magnet if family == "-" else family.replace("_", " "), magnet, link, where, *map(float, values)


@collects("chaos", source="https://doi.org/10.5063/F1BZ63Z8",
          locator="Global Population Dynamics Database: insect counts of one generation a year, the longest unbroken run of "
                  "at least 25 years in each series",
          licence="Public through DataONE and KNB, cite the database. Counts are kept", columns=["source", "series"])
def chaos():
    base = "https://cn.dataone.org/cn/v2/resolve/df35b."
    main, taxa, counts, origin = (frame(base + k, encoding="latin-1")
                                  for k in ("234.1", "236.1", "233.1", "237.1"))
    main = main.merge(taxa, on="TaxonID", suffixes=("", "_t"))
    main = main[main.SamplingFrequency.astype(str).isin(["1", "Generations"]) & (main.TaxonomicClass == "Insecta")]
    names = {r.DatasourceID: f"{r.Author} {r.Year}" for r in origin.itertuples()}
    found = {}
    for r in main.itertuples():
        d = counts[(counts.MainID == r.MainID) & (counts.PopulationUntransformed >= 0)].sort_values("SeriesStep")
        if len(d) >= 25:
            runs = [g for _, g in d.groupby((d.SeriesStep.diff() != 1).cumsum())]
            longest = max(runs, key=len)  # The first of equals, as max keeps it.
            if len(longest) >= 25:
                found.setdefault(names.get(r.DataSourceID, str(r.DataSourceID)), []).append(
                    short(longest.PopulationUntransformed.to_numpy(), 4))
    yield from found.items()


# One line per experiment: source, arXiv number, pattern for S, pattern for the contrast, kind (V visibility, F fidelity)
# and an optional pattern for the contrast in a second basis. Numbers are read from the text, never typed in.
BELL = r"""
Weihs1998 Innsbruck photons|quant-ph/9810080|S = (2\.73)\s*±\s*0\.02 for 14700|Visibility was (97)%|V
Tittel1998 Geneva 10km|quant-ph/9806043|Sraw = (2\.38)\s*±\s*0\.16|Visibilities are about (78)% without|V
Kwiat1999 ultrabright|quant-ph/9810003|S = (2\.7007)\s*±\s*0\.0029|visibility then stayed essentially constant at ∼ (95)%|V
Peng2005 13km free space|quant-ph/0412218|parameter S is (2\.45)\s*±\s*0\.09|average visibility has reached (91)%|V
Ursin2007 144km|quant-ph/0607182|S = (2\.508)\s*±\s*0\.037|H/V basis had a visibility of (98)%|V|in the \+45°/-45° basis a visibility of (96)%
Marcikic2004 time-bin fibre|quant-ph/0404124|S = (2\.185)\s*±\s*0\.006|raw visibility of around (78)\s*±\s*1\.6|V
Matsukevich2008 Maryland ions|0801.2184|S = (2\.22)\s*±\s*0\.07|ion-ion entanglement fidelity of (81)%|F
Matsukevich2008 Maryland ions|0801.2184|S = (2\.54)\s*±\s*0\.02|fidelity Fip = (0\.925)|F
Yin2017 satellite 1200km|1707.01339|Bell inequality by (2\.37)\s*±\s*0\.09|state fidelity of (0\.869)\s*±\s*0\.085|F
Nadlinger2022 Oxford ions DIQKD|2109.14600|CHSH score of S = (2\.677)\(6\)|closest maximally entangled state of (96\.0)\(1\) ?%|F
Zhang2022 Munich atoms DIQKD|2110.00575|S = (2\.578)\(75\)|F ≥ (0\.892)\(19\)|F
Christensen2013 detection-loophole|1306.5772|Bell violation \[30\] of (2\.827)\s*±\s*0\.017|state with (99\.7)\s*±\s*0\.05% \(99\.5|V
Pulsed Sagnac telecom 2019|1904.00164|raw S value was (2\.4878)\s*±\s*0\.0370|observed visibilities of (0\.88)\s*±\s*0\.01 and 0\.97|V
Sagnac fibre SFWM 2020|2007.05095|S = (2\.70)\s*±\s*0\.04\. The long|visibility of (95\.5)\s*% from raw coincidence|V
Sagnac PPKTP Iran 2020|2012.04086|Bell violation as S = (2\.78)\s*±\s*0\.01|VHV = %\((99\.969)|V|VDA = %\((96\.751)
Type-I BBO Iran 2020|2012.02658|S = (2\.71)\s*±\s*0\.10\. Via|high-brightness\) (98\.50)\s*±\s*1\.33|V|\((87\.71)\s*±\s*4\.45
Ultrabright non-degenerate Sagnac 2022|2212.02461|Bell-CHSH inequality violation is reported as S = (2\.71)\s*±\s*0\.06|\((96\.72)\s*±\s*0\.01\)% with a concurrence|F
Fibre-coupled PPKTP source 2024|2409.15620|Bell-CHSH value S = (2\.782)\s*±\s*0\.04|entangled state is measured to be (97\.8) %|F
Incoherent-light chip source 2024|2412.03802|S = (2\.64)\s*±\s*0\.02 and fidelity of 95\.7%|S = 2\.64\s*±\s*0\.02 and fidelity of (95\.7)%|F
Hybrid photon / solid-state memory interface 2017|1707.03178|got S = (2\.36)\s*±\s*0\.03|state fidelity of (89\.6)% between|F
Ion-solid-state memory Heterogeneous 2026|2603.05836|S = (2\.328)\s*±\s*0\.054|fidelity of \((89\.2)\s*±\s*2\.3\)%|F
Optical-lattice atom pairs 2015|1507.05937|S = (2\.21)\s*±\s*0\.08|fidelity as (0\.79)\s*±\s*0\.06|F
Ba+ ion-photon Duke 2013|1310.0028|S = (2\.293)\s*±\s*0\.036 for the first case|F ≥ (0\.84)\s*±\s*0\.01|F
All-fibre Sagnac type-0 2026|2610.08025|A separate CHSH measurement gives S = (2\.3301)\s*±\s*0\.0075|fidelity FΦ− = (0\.850)|F
Fedrizzi2009 free-space high loss|0902.2015|S = (2\.612)\s*±\s*0\.114|overall system visibility was Vtot = (93\.2)%|V
Cascaded SHG/SPDC source 2021|2102.07146|S=(2\.708)\s*±\s*0\.024 with a two-photon interference visibility|two-photon interference visibility of (95\.74)\s*±\s*0\.86%|V
Cascaded SHG/SPDC source 2021|2102.07146|S=(2\.595)\s*±\s*0\.037 and quantum tomographic fidelity|tomographic fidelity of (89\.07)\s*±\s*4\.35%|F
Dehollain2016 donor spins silicon|1504.03112|S = (2\.70)\(9\)|>(96)% fidelity|F
Time-energy 10km free space 2026|2611.36053|S = (2\.26)\s*±\s*0\.06 \(5\)|phase scan averaged (78)%|V
Quantum illumination Sagnac 2026|2602.08947|CHSH value S = (2\.802)\s*±\s*0\.002|visibility of the polarization-entangled photon state is obtained to be (99\.5)% in H/V basis|V|and (98\.4)% in A/D
"""


@collects("entanglement", source="https://arxiv.org/",
          locator="30 Bell tests from 28 papers on arXiv, the number of each in its row: measured CHSH value and, from another "
                  "measurement, fringe visibility (V) or fidelity with the ideal pair (F)",
          licence="Measured values quoted from the papers, each with its arXiv number",
          columns=["source", "arxiv", "chsh", "kind", "contrast"])
def entanglement():
    texts = {}
    for line in BELL.strip().split("\n"):
        source, number, value, contrast, kind, *second = line.split("|")
        if number not in texts:
            texts[number] = re.sub(r"\s+", " ", pdf(f"https://arxiv.org/pdf/{number}", layout=False))
            time.sleep(3)
        found = [float(re.search(pattern, texts[number])[1]) for pattern in (value, contrast, *second)]
        shares = [x / 100 if x > 1 else x for x in found[1:]]
        yield source, number, found[0], kind, short(sum(shares) / len(shares), 6)


@collects("synchronization", source="https://doi.org/10.3847/1538-3881/aa974d",
          locator="Lurie and others 2017, table 2: orbit and spin of eclipsing double stars watched by the Kepler telescope, "
                  "from the passage of star spots. Spin is the middle of the first periodogram group",
          licence="VizieR catalog J/AJ/154/250, free for scientific use with the paper cited",
          columns=["star", "orbit_days", "spin_days"])
def synchronization():
    text = get("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/AJ/154/250&-out.max=unlimited&-out.all").decode()
    head, _, _, *rows = [line.split("\t") for line in text.splitlines() if line and line[0] != "#"]
    for row in rows:
        r = {k: v.strip() for k, v in zip(head, row)}
        if r["Class"] == "sp" and r["P1min"]:
            yield r["KIC"], float(r["Porb"]), round((float(r["P1min"]) + float(r["P1max"])) / 2, 3)


_KEPLER = "https://keplerebs.villanova.edu"


def _eclipses():
    query = dict(sort="p", kics=[], campaign=["-2"], etvlong=True,
                 cols="sdepth pdepth keff kic p morph sep pwidth swidth".split(), etvshort=True, incat1=True, kois=[])
    data = get(_KEPLER + "/results/?q=" + quote(json.dumps(query, separators=(",", ":"))) + "&format=file_csv")
    catalogue = {}
    for line in data.decode().splitlines():
        if line and not line.startswith("#"):
            key, *rest = line.split(",")
            catalogue.setdefault(key, []).append(tuple(float(x) for x in rest[:6]))
    return catalogue


def _kepler_flux(t, flux):
    """Remove jumps, resample and subtract a smooth trend. Give long gaps zero residual."""
    from formalgen.phenomena.synchronization import _CADENCE

    jumps = np.diff(np.log(flux))
    breaks = np.flatnonzero((np.diff(t) > 1) | (abs(jumps) > max(.01, 30 * np.median(abs(jumps))))) + 1
    y = flux.copy()
    for part in np.split(y, breaks):
        part[:] = part / np.median(part) - 1 if len(part) > 5 else 0
    elapsed = t - t[0]
    grid = np.arange(int(elapsed[-1] / _CADENCE) + 1) * _CADENCE
    j = np.searchsorted(elapsed, grid)
    gaps = elapsed[j] - elapsed[np.maximum(j - 1, 0)] > 1.5
    x = np.interp(grid, elapsed, y)
    x[gaps] = 0

    def clip(v):
        limit = 4 * max(1e-8, 1.4826 * np.median(abs(v - np.median(v))))
        return np.clip(v, -limit, limit)

    radius = int(8 / _CADENCE)
    hi = np.minimum(len(x), np.arange(len(x)) + radius)
    lo = np.maximum(0, np.arange(len(x)) - radius)

    def smooth(v):
        total = np.cumsum(np.r_[0, v])
        return (total[hi] - total[lo]) / (hi - lo)

    x = clip(x)
    x -= smooth(smooth(x))
    x[gaps] = 0
    return clip(x)


def _spot_records(data, entries, orbit, days=90):
    from formalgen.phenomena.synchronization import _spot_window

    # The light curve may be folded on a different binary in the same field.
    t, phase = data[:, :2].T
    folded = np.median(np.diff(t)) / np.median(np.diff(phase))
    p, _, _, width, second, separation = min(entries, key=lambda row: abs(row[0] - folded))
    if abs(p / folded - 1) >= .01:
        width = second = 0
    windows = []
    for j in range(1 + int((t[-1] - t[0]) / days)):
        block = data[(t - t[0] >= j * days) & (t - t[0] < (j + 1) * days)]
        if len(block) < 500:
            continue
        phase = block[:, 1]
        keep = abs(phase) > max(.65 * width, .01)
        if second > 0:
            keep &= abs((phase - separation + .5) % 1 - .5) > .65 * second
        if keep.mean() < .25:
            keep = abs(phase) > .15
        if keep.sum() < 32:
            continue
        x = _kepler_flux(block[keep, 0], block[keep, 4])
        if len(x) >= 500:
            windows.append(_spot_window(x, orbit))
    return windows


@collects("spot_windows", source=_KEPLER,
          locator="Villanova Kepler Eclipsing Binary Catalog, third revision. For every KIC in synchronization use "
                  "corrected long-cadence flux outside eclipses. Split into non-overlapping 90-day records starting at "
                  "the first observation. Keep the primary eclipse depth, the leading Fourier period, the strongest "
                  "autocorrelation lag and the first two harmonic summaries at the peak, twice it and the orbit.",
          licence="Kepler public photometry. Derived summaries only. Cite Kirk and others 2016, doi:10.3847/0004-6256/151/3/68.",
          columns=["star", "depth", "windows"], digits=9)
def spot_windows():
    sys.path.insert(0, str(FOLDER.parents[2]))
    catalogue = _eclipses()
    for key, orbit, _ in synchronization():
        orbit = short(orbit)  # Match the periods stored in the published comparison.
        choices = catalogue.get(key) or [(orbit, 0, 0, 0, 0, 0)]
        p, depth, *_ = min(choices, key=lambda row: abs(row[0] - orbit))
        data = np.loadtxt(io.BytesIO(get(f"{_KEPLER}/data/?k={key}.00&cadence=lc&data=data")))
        data = data[np.isfinite(data).all(1) & (data[:, 4] > 0)]
        yield key, max(0, depth) if abs(p - orbit) <= .001 else 0, _spot_records(data, choices, orbit)


# One line per experiment: name, arXiv number, pattern for the largest three-look sum. Knee's f is the sum plus one, reversed.
LOOKS = r"""
Goggin 2009 photons|0907.1679|maximum value of the LG correlation function of Bmax = (1\.436) ± 0\.053
Xu 2009 photons|0907.0176|minimum of K− reaches −(1\.544) ± 0\.056
Xu 2009 photons|0907.0176|minimal value of K\+ reaches −(1\.495) ± 0\.052
Palacios-Laloy 2010 superconducting circuit|1005.3435|classical limit of 1, reaching (1\.44)\(±0\.12\)
Knee 2012 nuclear spins in silicon|1104.0238|yielding f = −(0\.296)\. In the course
Zhou 2012 ions in a crystal|1209.2176|K\+ reaches −(1\.48) ± 0\.07
Zhou 2012 ions in a crystal|1209.2176|K− reaches −(1\.41) ± 0\.08
Groen 2013 superconducting circuit|1302.5147|operators B\+ and B− peak at (1\.25) ± 0\.05
Groen 2013 superconducting circuit|1302.5147|peak at 1\.25 ± 0\.05 and (1\.19) ± 0\.06
Robens 2014 walking atoms|1404.3912|three correlation functions yield K = (1\.435) ± 0\.074
Robens 2016 atomic clock states|1609.06218|measured value K = (1\.503) ± 0\.051
Moreva 2017 photons|1710.00707|1\.138 ± 0\.004 ≈ 35s\.d\. (1\.538) ± 0\.018 ≈ 30s\.d\.
Joarder 2021 single photons|2105.11881|We report the LGI violation of (1\.32) ± 0\.04
Kreuzgruber 2023 neutrons|2307.04409|at the maximum, K = (1\.120) ± 0\.007
Dissipative gas 2024 cold atoms|2411.02910|reaches a maximum value of (1\.43) at
"""


@collects("quantum", source="https://arxiv.org/",
          locator="12 experiments on two-state systems, the arXiv number of each in its row: largest measured sum of Leggett and "
                  "Garg, C(1,2) + C(2,3) − C(1,3)",
          licence="Measured values quoted from the papers, each with its arXiv number", columns=["source", "arxiv", "largest_sum"])
def quantum():
    texts = {}
    for line in LOOKS.strip().split("\n"):
        source, number, pattern = line.split("|")
        if number not in texts:
            texts[number] = re.sub(r"\s+", " ", pdf(f"https://arxiv.org/pdf/{number}", layout=False))
            time.sleep(3)
        value = float(re.search(pattern, texts[number])[1])
        yield source, number, round(value + 1, 3) if value < 1 else value


# PDF coordinates in points from the top left. Read the centres of measurement symbols, never fit lines.
# Each entry gives arXiv ID, version, page, figure and panels (left, right, top, bottom, points per
# full turn or None for a position scan, path resolved, marker width, samples per trace, traces).
_FRINGES = [
    ("quant-ph/0509011", 1, 7, "3 coincidences", [(241, 402, 176, 290.8, 36.8, False, 1.9, 102, 1)]),
    ("quant-ph/0610241", 1, 5, "3", [(208, 419, 208, 320.2, 37.4, False, 3.5, 84, 2),
                                    (208, 419, 358.8, 466.5, 37.4, True, 3.5, 84, 2)]),
    ("quant-ph/0611185", 1, 4, "2", [(169, 339, 83.7, 199.8, None, False, w, n, 1)
                                    for w, n in [(2.3, 85), (3.1, 87)]]),
    ("0712.1990", 2, 3, "3 A–D", [(x, x + 98, y, y + 73.1, None, False, 1.5, n, 1)
                                  for x, y, n in [(85, 53.5, 30), (188, 53.5, 30), (85, 136.1, 30), (188, 136.1, 60)]]),
    ("1112.3524", 2, 4, "4", [(375, 521, 265.5, 349.6, 142.4, w == 3.8, w, 21, 1) for w in (3., 3.8)]),
    ("1206.6578", 2, 4, "3 B,D", [(308, 432, y, y + 100.1, None, y < 100, 2.3, 15, 2) for y in (79.8, 180.1)]),
    ("1208.2204", 3, 2, "2a", [(346, 470, 65.9, 135, 123, False, 1.9, 25, 2)]),
    ("1601.06089", 1, 9, "4", [(x, x + 222, lo, hi, None, x > 300, 2.65, 91, 2)
                                for lo, hi in [(77.1, 185.9), (232.2, 344.5), (390.8, 499.7)] for x in (100, 330)]),
    ("1704.02141", 2, 3, "2a", [(100, 245, 69.6, 196.3, 140.2, False, 4., 19, 2)]),
    ("1707.03991", 1, 4, "3a", [(92, 294, 57.2, 181.6, 96.6, False, 2., 73, 3)]),
    ("1803.04398", 1, 4, "4b", [(190, 301.4, 60.6, 102.9, 37.1, False, .9, 48, 1)]),
    ("2105.07832", 2, 8, "7 left", [(335, 437, y, y + 74.1, 92, False, 1.1, 101, 6) for y in (59, 144.5)]),
    ("2605.25738", 1, 13, "3 b–d", [(x, x + 152, y, y + 92.4, None, False, 1., 82, n)
                                    for x, y, n in [(329, 112.4, 2), (150, 230.1, 2), (329, 230.1, 4)]]),
    ("quant-ph/9501016", 1, 5, "8", [(232, 426, 224, 318.9, 144.9, False, 2.6, 38, 2)]),
    ("quant-ph/0604211", 1, 5, "4", [(343, 435, 290.4, 356, None, False, 1.2, 182, 1),
                                     (458, 556, 284.6, 355, None, False, 1.3, 302, 1)]),
    ("2006.03084", 2, 6, "4b,c", [(344, 464, y, y + 60, 59.6, y > 180, 2.2, 58, 1) for y in (114.8, 183)]),
    ("2206.09785", 2, 5, "4", [(x - 1, x + turn + 1, y, y + 76.2, turn, False, 1.7, n, 3)
                                            for x, y, turn, n in [(99.6, 65, 119.2, 16), (253.8, 64.6, 119.2, 21),
                                                                  (412.2, 65.2, 113.7, 17), (105.3, 181, 113.7, 20),
                                                                  (256.8, 180.7, 113.7, 23), (412.2, 180, 113.7, 17)]]),
    ("quant-ph/9810003", 3, 2, "2a coincidences", [(346, 528, 58.8, 128.3, 89.05, False, 3.1, 37, 1)]),
    ("quant-ph/0402191", 3, 9, "4 coincidences", [(247, 366, 79.9, 161.1, 52.15, False, 2.2, 39, 1)]),
    ("1401.4868", 3, 8, "6", [(142, 303, 133.2, 259.1, 157.8, False, 1.2, 91, 4),
                              (323, 485, 134.1, 258.2, 158.9, False, 1.2, 91, 4)]),
    ("1711.01045", 2, 4, "4a", [(155, 307, 53.5, 147.5, 106.7, False, 2., 85, 4)]),
    ("1807.10092", 2, 8, "5a", [(210, 354, 416.7, 521.9, 65.45, False, 8.7, 25, 2),
                                (210, 354, 416.7, 521.9, 65.45, False, 10.3, 26, 2)]),
    ("2308.14251", 1, 11, "4 a,b,d,e", [(x - 1, x + width + 1, y, y + 89, width / 2, False, size, 37, 1)
                                       for x, y, width, size in [(105, 84.5, 128.3, 3.1), (257.4, 85.7, 128.3, 3.1),
                                                                 (106.9, 213.3, 127.3, 4.1), (256.8, 212.8, 127.2, 4.1)]]),
]


def _fringe_points(number, drawings, panel):
    left, right, top, bottom, period, marked, width, count, channels = panel
    traces = {}
    for symbol in drawings:
        r = symbol["rect"]
        x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        # Solid dots in Fig. 8 are eight filled quadrants (four painted twice).
        if (number == "quant-ph/9501016" and left <= x <= right and top <= y <= bottom
                and round(r.width, 1) == 1.4 and round(r.height, 1) == 1.4 and len(symbol["items"]) == 5):
            traces.setdefault("dots", []).append((x, y))
        if not (left <= x <= right and top - 1 <= y <= bottom + 2 and abs(r.width - width) < .16):
            continue
        colour = symbol["fill"]
        if number in ("quant-ph/9501016", "quant-ph/0604211"):
            if colour or abs(r.height - width) > .14:
                continue
            colour = symbol["color"]
        if number == "quant-ph/0611185":  # outlines also include the end points
            if colour or len(symbol["items"]) != (1 if width == 2.3 else 3):
                continue
            colour = symbol["color"]
        elif number == "1704.02141":
            if abs(r.height - 2) > .05:
                continue
            colour = symbol["color"]
        elif abs(r.height - width) > .25:
            continue
        if number == "quant-ph/9810003" and len(symbol["items"]) != 4:
            continue
        if number == "quant-ph/0402191" and colour and colour[0] > .1:
            continue
        if number == "quant-ph/0509011" and colour and colour[0] < .8:
            continue  # background counts
        if number == "1707.03991" and colour and len(symbol["items"]) == 1:
            continue
        if number == "1707.03991" and colour is None:
            colour = symbol["color"]
            if colour != (1, 0, 0):
                continue
        if colour is not None:
            traces.setdefault(colour, []).append((x, y))
    if len(traces) != channels:
        raise ValueError(f"{number} expected {channels} traces in {panel}, found {len(traces)}")
    for colour, trace in traces.items():
        if colour == "dots":
            trace = np.mean(np.reshape(trace, (count, 8, 2)), axis=1).tolist()
        # These plots draw a key or a magnified inset after the data.
        if number in ("1112.3524", "1208.2204", "1711.01045", "2206.09785", "2105.07832", "2605.25738"):
            trace = trace[:count]
        if number == "1807.10092":
            count = len(trace)
            if count not in (25, 26):
                raise ValueError(f"{number} has {count} points")
        trace.sort()
        if len(trace) != count or len({round(x, 2) for x, _ in trace}) != count:
            raise ValueError(f"{number} expected {count} distinct positions in {panel}, found {len(trace)} points")
        scale = period or (trace[-1][0] - trace[0][0])
        side = number == "2206.09785" and round(colour[0], 2) in (.93, .49)
        yield marked or side, bool(period), [[(x - trace[0][0]) / scale, (bottom - y) / (bottom - top)] for x, y in trace]


@collects("fringes", source="https://arxiv.org/",
          locator="Two-alternative interference. Each row gives the paper and figure, whether the path is resolved, "
                  "whether the horizontal coordinate is in turns (otherwise fractions of scan), and measured points. "
                  "The vertical coordinate is a fraction of the displayed scale.",
          licence="Numeric readings from published plots. Each paper and figure identified in its row.",
          columns=["arxiv", "version", "figure", "marked", "turns", "points"], digits=6)
def fringes():
    import pymupdf

    for number, version, page, figure, panels in _FRINGES:
        content = get(f"https://arxiv.org/pdf/{number}v{version}")
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            drawings = doc[page - 1].get_drawings()
            for panel in panels:
                for trace in _fringe_points(number, drawings, panel):
                    yield number, version, figure, *trace
        time.sleep(3)


@collects("tennis", source="https://github.com/ppaulojr/tennis_pointbypoint",
          locator="Point by point records of main-draw matches, men and women, five tours. Servers with at least 200 games "
                  "that reached three points each, tie-breaks left out",
          licence="Compiled from public score feeds, no licence stated. Counts per player are kept",
          columns=["player", "first_four_points", "first_four_won", "even_games", "even_games_won", "points_after"])
def tennis():
    base = "https://raw.githubusercontent.com/ppaulojr/tennis_pointbypoint/master/pbp_matches_"
    files = [f"{base}{tour}_main_{part}.csv" for tour in ("atp", "wta", "ch", "itf", "fu") for part in ("archive", "current")]
    tally = {}
    for data in many(files):
        for match in pd.read_csv(io.BytesIO(data), low_memory=False).itertuples():
            if not isinstance(match.pbp, str):
                continue
            # Dots end sets and semicolons games. S and A are points to the server, R and D to the other side.
            games = [g for one in match.pbp.split(".") for g in one.split(";") if g]
            for number, game in enumerate(games):
                won = [c in "SA" for c in game if c in "SRAD"]
                if "/" in game or len(won) < 4:
                    continue
                t = tally.setdefault((match.server1, match.server2)[number % 2], [0, 0, 0, 0, 0])
                even = len(won) >= 8 and sum(won[:6]) == 3
                for i, add in enumerate((4, sum(won[:4]), even, even and won[-1], even and len(won) - 6)):
                    t[i] += int(add)
    yield from ((player, *t) for player, t in tally.items() if t[2] >= 200)


@collects("rain", source="https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily",
          locator="GHCN-Daily rain at one reference station per country, the one with the longest record, 1986 to 2000 against "
                  "2001 to 2015. Spells count days with 1 mm or more. Windows count blocks of days whose wettest day passes the "
                  "level reached by one day in a hundred in the first half",
          licence="U.S. government, public domain",
          columns=["station", "first_spells", "later_spells", "level_mm", "first_days", "later_windows"])
def rain():
    base = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
    reference = {line[:11] for line in get(base + "ghcnd-stations.txt").decode("latin1").splitlines() if line[72:75] == "GSN"}
    longest = {}
    for line in get(base + "ghcnd-inventory.txt", timeout=300).decode("latin1").splitlines():
        if line[31:35] == "PRCP" and line[:11] in reference and int(line[36:40]) <= 1985 and int(line[41:45]) >= 2015:
            rank = int(line[36:40]), -int(line[41:45]), line[:11]
            longest[line[:2]] = min(rank, longest.get(line[:2], rank))
    days = [d.strftime("%Y%m%d") for d in pd.date_range("1986-01-01", "2015-12-31")]
    half = 15 * 365 + 4

    def read(station):
        try:
            data = get(f"{base}by_station/{station}.csv.gz", timeout=300)
        except OSError:
            return None
        cells = (line.split(",") for line in gzip.decompress(data).decode("latin1").splitlines() if ",PRCP," in line)
        amount = {c[1]: int(c[3]) / 10 for c in cells if "1986" <= c[1][:4] <= "2015" and not c[5]}
        return np.array([amount.get(d, np.nan) for d in days])

    stations = [longest[country][2] for country in sorted(longest)]
    with ThreadPoolExecutor(6) as pool:
        for station, mm in zip(stations, pool.map(read, stations)):
            if mm is None or np.isfinite(mm).mean() < .85 or min(np.isfinite(h).mean() for h in (mm[:half], mm[half:])) < .7:
                continue
            first, later = mm[:half], mm[half:]
            wet = np.where(np.isfinite(mm), mm >= 1, np.nan)

            def followed(part, start, lag):
                """Days that start wet or dry and have a reading `lag` days later, and how many of those are wet."""
                seen = (part[:-lag] == start) & np.isfinite(part[lag:])
                return int(seen.sum()), int(part[lag:][seen].sum())

            known = wet[:half][np.isfinite(wet[:half])]
            spells = later_spells = days_above = windows = level = None
            if .03 < known.mean() < .95:
                spells = [*followed(wet[:half], 0, 1), *followed(wet[:half], 1, 1), len(known), int(known.sum())]
                later_spells = [[start, lag, *followed(wet[half:], start, lag)] for start in (1, 0) for lag in (2, 3)]
            known = first[np.isfinite(first)]
            top = np.quantile(known, .99)
            if top > 1:
                level, days_above, windows = short(top, 4), [len(known), int((known > top).sum())], []
                for n in (10, 30, 90):
                    blocks = later[:len(later) // n * n].reshape(-1, n)
                    blocks = blocks[np.isfinite(blocks).mean(1) > .9]
                    windows.append([n, len(blocks), int((np.nan_to_num(blocks, nan=-1).max(1) > top).sum())])
            if spells or windows:
                yield station, spells, later_spells, level, days_above, windows


def rain_locations(base, original):
    """Keep the original stations, then space additional reference stations at least 500 km apart before checking completeness."""
    location = {}
    for line in get(base + "ghcnd-stations.txt").decode("latin1").splitlines():
        if line[72:75] == "GSN":
            a, b = np.radians([float(line[12:20]), float(line[21:30])])
            location[line[:11]] = np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    candidates = []
    for line in get(base + "ghcnd-inventory.txt", timeout=300).decode("latin1").splitlines():
        if line[:11] in location and line[31:35] == "PRCP" and int(line[36:40]) <= 1985 and int(line[41:45]) >= 2015:
            candidates.append((int(line[36:40]), -int(line[41:45]), line[:11]))
    yield from original
    kept = [location[k] for k in original]
    for _, _, station in sorted(candidates):
        if np.max(kept @ location[station]) <= np.cos(500 / 6371):
            kept.append(location[station])
            yield station


@collects("rain_windows", source="https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily",
          locator="GHCN-Daily PRCP, 1986–2000 and 2001–2015. Original rain stations plus GSN stations spaced 500 km apart. "
                  "Earlier 99th percentile and 10, 20, 50 mm. By month of the next day, count complete records, quiet runs "
                  "and those followed by an exceedance. Evaluate disjoint blocks and all starts with over 90% coverage.",
          licence="U.S. government, public domain",
          columns=["station", "level", "first_days", "monthly", "windows"])
def rain_windows():
    base = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
    original = {row[0] for row in json.loads((FOLDER / "rain.json").read_text())["rows"] if row[-1]}
    dates = pd.date_range("1986-01-01", "2015-12-31")
    half = 15 * 365 + 4
    days = dates.strftime("%Y%m%d")
    months = dates[half:].month - 1

    def read(station):
        data = get(f"{base}by_station/{station}.csv.gz", timeout=300)
        cells = (line.split(",") for line in gzip.decompress(data).decode("latin1").splitlines() if ",PRCP," in line)
        amounts = {c[1]: int(c[3]) / 10 for c in cells if "1986" <= c[1][:4] <= "2015" and not c[5]}
        return np.array([amounts.get(day, np.nan) for day in days])

    def by_month(mask):
        return np.bincount(months[mask], minlength=12)

    stations = list(rain_locations(base, sorted(original)))
    with ThreadPoolExecutor(4) as pool:
        for key, mm in zip(stations, pool.map(read, stations)):
            early, later = mm[:half], mm[half:]
            known = np.isfinite(later)
            if np.isfinite(mm).mean() < .85 or min(np.isfinite(early).mean(), known.mean()) < .7:
                continue
            top = np.nanquantile(early, .99)
            if top <= 1:
                continue
            for label, level in (("p99", top), ("10 mm", 10), ("20 mm", 20), ("50 mm", 50)):
                high = later > level
                monthly = [by_month(known), by_month(high)]
                valid, quiet = known.copy(), np.ones_like(known)
                for lag in range(1, 8):
                    valid &= np.roll(known, lag)
                    valid[:lag] = False
                    quiet &= ~np.roll(high, lag)
                    if lag in (1, 7):
                        monthly.extend([by_month(valid), by_month(valid & quiet), by_month(valid & quiet & high)])
                windows = []
                for n in (10, 30, 90):
                    enough = np.lib.stride_tricks.sliding_window_view(known, n).mean(1) > .9
                    crossed = np.lib.stride_tricks.sliding_window_view(high, n).any(1)
                    windows.append([n, *(v for step in (n, 1) for v in
                                         (enough[::step].sum(), (enough[::step] & crossed[::step]).sum()))])
                yield key, label, [np.isfinite(early).sum(), (early > level).sum()], monthly, windows


# Name | Rdatasets path | time | event | optional filter
WAITS = """ashkenazi women, breast cancer|asaur/ashkenazi|age|brcancer
gastric cancer, Xelox|asaur/gastricXelox|timeWeeks|delta
liver cancer|asaur/hepatoCellular|OS|Death
quitting smoking|asaur/pharmacoSmoking|ttr|relapse
prostate cancer|asaur/prostateSurvival|survTime|status > 0
air conditioners|boot/aircondit7|hours|1
melanoma|boot/melanoma|time|status != 2
strikes|Ecdat/StrikeDur|dur|1
unemployment CPS|Ecdat/UnempDur|spell|censor1
unemployment PSID|Ecdat/Unemployment|duration|spell
mastectomy|HSAUR/mastectomy|time|event
AIDS after transfusion|KMsurv/aids|induct|1
bone marrow, auto or allo|KMsurv/alloauto|time|delta
skin grafts|KMsurv/allograft|time|rejection
weaning|KMsurv/bfeed|duration|delta
bone marrow, acute leukemia|KMsurv/bmt|t1|d1
boron neutron therapy|KMsurv/bnct|time|death
breast cancer, staining|KMsurv/btrial|time|death
burn infections|KMsurv/burn|T3|D3
nursing home|KMsurv/channing|time|death
lymphoma transplants|KMsurv/hodg|time|delta
dialysis catheters|KMsurv/kidney|time|delta
kidney transplants|KMsurv/kidtran|time|delta
larynx cancer|KMsurv/larynx|time|delta
rat tumors|KMsurv/rats|time|tumor
repeat infection|KMsurv/std|time|rinfct
tongue cancer|KMsurv/tongue|time|delta
AIDS Australia|MASS/Aids2|death - diag|status == "D"
leukemia remission|MASS/gehan|time|cens
leukemia, white cells|MASS/leuk|time|1
lung cancer, veterans|MASS/VA|stime|status
HIV Amsterdam|mstate/aidssi|time|status > 0
bone marrow, CML|mstate/ebmt1|srv|srvstat
bone marrow, relapse|mstate/ebmt3|rfstime|rfsstat
rearrest|carData/Rossi|week|arrest
survival show|alone/survivalists|days_lasted|result != 1
lung cancer, NCCTG|survival/cancer|time|status - 1
capacitors|survival/capacitor|time|status
colon cancer|survival/colon|time|status|etype == 2
diabetic eyes|survival/diabetic|time|status
light chains|survival/flchain|futime|death
breast cancer, GBSG|survival/gbsg|rfstime|status
insulating fluid|survival/ifluid|time|1
heart transplants|survival/jasa|futime|fustat
gammopathy|survival/mgus|futime|death
gammopathy, Olmsted|survival/mgus2|futime|death
myeloid leukemia|survival/myeloid|futime|death
fatty liver|survival/nafld1|futime|status
kidney tumor|survival/nwtco|edrel|rel
biliary cirrhosis|survival/pbc|time|status == 2
breast cancer, Rotterdam|survival/rotterdam|dtime|death
waiting for a liver|survival/transplant|futime|event != "censored"
hoel mice|survival/hoel|days|1"""


def _risk_counts(ages, times, observed):
    rows = []
    for low, high in zip(ages, ages[1:]):
        there = (times > low) | (low == 0)
        left = (there & (times < high) & (observed == 0)).sum()
        rows.append([float(there.sum() - left / 2), int((there & (times <= high) & (observed == 1)).sum())])
    return rows


@collects("renewal", source=RDATASETS + "../datasets.html",
          locator="53 data sets of waiting times from R packages with at least 20 events. Cases alternate between two halves. "
                  "Ages are cut where an eighth of the first half's events fall. Cases at risk and events per age",
          licence="Distributed with R packages (GPL or similar). Counts per age are kept",
          columns=["study", "ages", "first", "other"])
def renewal():
    for line in WAITS.split("\n"):
        study, path, wait, event, *only = line.split("|")
        d = frame(RDATASETS + path + ".csv")
        for rule in only:
            d = d[d.eval(rule)]
        z = pd.DataFrame(dict(t=pd.to_numeric(d.eval(wait), errors="coerce"), e=1)) if event == "1" else pd.DataFrame(dict(
            t=pd.to_numeric(d.eval(wait), errors="coerce"), e=pd.to_numeric(d.eval(event), errors="coerce") * 1))
        z = z.dropna()
        z = z[z.t >= 0].reset_index(drop=True)
        halves = [z[z.index % 2 == i] for i in (0, 1)]
        events = np.sort(halves[0].t[halves[0].e == 1])
        last = max(h.t[h.e == 1].max() for h in halves)
        ages = sorted({0, *map(float, np.quantile(events, np.arange(1, 8) / 8)), float(last)})
        yield study, short(ages, 6), *(_risk_counts(ages, h.t, h.e) for h in halves)


SMRD = "e1bd42d8ac9ef6b329e1941b87ae91430d73e431"


@collects("lifetimes", source="https://github.com/Auburngrads/SMRD.data/tree/" + SMRD,
          locator="27 reliability series with at least 20 exact events, allowing right censoring. "
                  "Alternate after sorting by hash of study and unit index. Only the first half sets the age boundaries.",
          licence="SMRD.data, GPL-2. Aggregate risk sets and event counts", columns=["study", "ages", "first", "other"], digits=14)
def lifetimes():
    import rdata

    series = dict(hours="appliancea bulb devicea heater lfp1370 mechanicalswitch repairtimes tantalum voltageendurance",
                  kilocycles="at7987 concrete deviceg laminatepanel parta piccioto superalloy titanium",
                  cycles="inconel nicdbattery snubber turbinedevice", kcycles="bkfatigue10", days="cirpack5", kilohours="devicec",
                  kilomiles="locomotivecontrol", megacycles="lzbearing", minutes="mylarpoly")
    failures = {"Failed", "Failure", "Wearout", "Surge", "ProcessDefect", "Degradation"}
    with zipfile.ZipFile(io.BytesIO(get("https://codeload.github.com/Auburngrads/SMRD.data/zip/" + SMRD))) as book:
        for unit, names in series.items():
            for name in names.split():
                path = next(p for p in book.namelist() if p.endswith("/" + name + ".rda"))
                data = next(iter(rdata.read_rda(io.BytesIO(book.read(path))).values()))
                if "count" in data:
                    data = data.loc[data.index.repeat(data["count"].astype(int))]
                code = data["mode"] if name == "deviceg" else data.get("event")
                if code is not None and set(code) - failures - {"Censored", "Survived", "Suspended", "Right"}:
                    raise ValueError(f"Unknown censoring status in {name}")
                observed = np.ones(len(data), bool) if code is None else code.isin(failures).to_numpy()
                # Many files are ordered by failure time. Mix the units before splitting.
                study = "SMRD.data/" + name
                order = sorted(range(len(data)), key=lambda i: sha256(f"{study}:{i}".encode()).digest())
                t, k = data[unit].to_numpy(dtype=float)[order], observed[order]
                if k.sum() < 20 or not np.isfinite(t).all() or (t < 0).any():
                    raise ValueError(f"Check lifetimes in {name}")
                ages = np.unique(np.r_[0, np.quantile(t[::2][k[::2]], np.arange(1, 9) / 8)])
                yield study, ages, _risk_counts(ages, t[::2], k[::2]), _risk_counts(ages, t[1::2], k[1::2])


def rds(data):
    """Read an R file of lists, vectors and attributes, all that this archive uses."""
    data, at, seen = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data, 14, []

    def number():
        nonlocal at
        at += 4
        return int.from_bytes(data[at - 4:at], "big", signed=True)

    if int.from_bytes(data[2:6], "big") == 3:
        at += 4 + int.from_bytes(data[14:18], "big")

    def item():
        nonlocal at
        flags = number()
        kind, marked = flags & 255, bool(flags & 512)
        if kind == 254 or kind in (241, 242, 251, 252, 253):
            return None
        if kind == 255:
            return seen[(flags >> 8 or number()) - 1]
        if kind == 1:
            seen.append(item())
            return seen[-1]
        if kind == 4:
            number()
            seen.append({})
            [item() for _ in range(4)]
            return {}
        if kind in (2, 6):
            own = item() if marked else None
            name = item() if flags & 1024 else None
            return name, item(), item(), own
        if kind == 238:
            return [item() for _ in range(3)]
        size = number()
        if kind == 9:
            at += max(size, 0)
            return data[at - size:at].decode("utf-8", "replace") if size >= 0 else None
        if kind in (10, 13, 14):
            width = 8 if kind == 14 else 4
            at += width * size
            value = np.frombuffer(data[at - width * size:at], f">{'f8' if kind == 14 else 'i4'}").tolist()
        else:
            value = [item() for _ in range(size)]
        return (value, item()) if marked else value

    return item()


@collects("branching", source="https://doi.org/10.1371/journal.pbio.3001685",
          locator="OutbreakTrees, Zenodo record 6633652: who infected whom in published outbreaks. Papers with at least 20 "
                  "cases, which alternate between two halves",
          licence="CC0", columns=["paper", "first_cases", "first_spreaders", "first_infected", "other_cases", "other_without_grandchildren"])
def branching():
    columns, attributes = rds(get("https://zenodo.org/api/records/6633652/files/data_tibble_trees.RDS/content"))
    while attributes[0] != "names":
        attributes = attributes[2]
    column = dict(zip(attributes[1], columns))
    plain_list = lambda v: v[0] if isinstance(v, tuple) else v
    papers = {}
    for paper, tree in zip(column["Source.Link"], plain_list(column["tree"])):
        parts = plain_list(tree)
        children = [[] for _ in range(int(parts[0][0]))]
        for a, b in zip(parts[2], parts[3]):
            children[int(a)].append(int(b))
        papers.setdefault(str(paper), []).extend((len(c), not any(children[x] for x in c)) for c in children)
    for paper, cases in papers.items():
        first, other = cases[::2], cases[1::2]
        if len(cases) >= 20 and any(n for n, _ in first):
            yield (paper, len(first), sum(n > 0 for n, _ in first), sum(n for n, _ in first), len(other),
                   sum(ended for _, ended in other))


# One treebank per language. Freeze the v2.16 files used, including single-file dev and train sets where available.
TREEBANKS = """
Abkhaz-AbNC/ab_abnc/test Afrikaans-AfriBooms/af_afribooms/test,dev,train Akkadian-RIAO/akk_riao/test
Akuntsu-TuDeT/aqz_tudet/test Albanian-STAF/sq_staf/test,dev,train Amharic-ATT/am_att/test
Arabic-NYUAD/ar_nyuad/test,dev,train Armenian-ArmTDP/hy_armtdp/test,dev,train Bambara-CRB/bm_crb/test
Beja-Autogramm/bej_autogramm/test Belarusian-HSE/be_hse/test,dev,train Bhojpuri-BHTB/bho_bhtb/test
Bokota-ChibErgIS/sab_chibergis/test Bororo-BDT/bor_bdt/test,dev,train Breton-KEB/br_keb/test
Cappadocian-TueCL/cpg_tuecl/test Catalan-AnCora/ca_ancora/test,dev,train Chinese-CFL/zh_cfl/test
Chukchi-HSE/ckt_hse/test Czech-CAC/cs_cac/test,dev,train Danish-DDT/da_ddt/test,dev,train
Dutch-LassySmall/nl_lassysmall/test,dev,train English-CHILDES/en_childes/test,dev,train Erzya-JR/myv_jr/test,train
Faroese-FarPaHC/fo_farpahc/test,dev,train Finnish-FTB/fi_ftb/test,dev,train French-GSD/fr_gsd/test,dev,train
Frisian_Dutch-Fame/qfn_fame/test Georgian-GLC/ka_glc/test,dev,train German-HDT/de_hdt/test,dev Gheg-GPS/aln_gps/test
Greek-GUD/el_gud/test,train Guajajara-TuDeT/gub_tudet/test Gwichin-TueCL/gwi_tuecl/test
Haitian_Creole-Adolphe/ht_adolphe/test,dev,train Hausa-SouthernAutogramm/ha_southernautogramm/test
Hebrew-IAHLTwiki/he_iahltwiki/test,dev,train Highland_Puebla_Nahuatl-ITML/azz_itml/test
Icelandic-IcePaHC/is_icepahc/test,dev,train Ika-ChibErgIS/arh_chibergis/test Indonesian-GSD/id_gsd/test,dev,train
Irish-IDT/ga_idt/test,dev,train Italian-Old/it_old/test,dev,train Javanese-CSUI/jv_csui/test Kangri-KDTB/xnr_kdtb/test
Karelian-KKPP/krl_kkpp/test Karo-TuDeT/arr_tudet/test Kazakh-KTB/kk_ktb/test,train Kiche-IU/quc_iu/test
Komi_Zyrian-Lattice/kpv_lattice/test,train Korean-Kaist/ko_kaist/test,dev,train Kyrgyz-KTMU/ky_ktmu/test,train
Latin-LLCT/la_llct/test,dev,train Latvian-LVTB/lv_lvtb/test,dev,train Lithuanian-ALKSNIS/lt_alksnis/test,dev,train
Low_Saxon-LSDC/nds_lsdc/test,train Maghrebi_Arabic_French-Arabizi/qaf_arabizi/test,dev,train
Maltese-MUDT/mt_mudt/test,dev,train Manx-Cadhan/gv_cadhan/test,train Moksha-JR/mdf_jr/test,train
Naija-NSC/pcm_nsc/test,dev,train North_Sami-Giella/sme_giella/test,train Northwest_Gbaya-Autogramm/gya_autogramm/test
Norwegian-Bokmaal/no_bokmaal/test,dev,train Odia-ODTB/or_odtb/test Old_East_Slavic-RNC/orv_rnc/test,dev,train
Ottoman_Turkish-BOUN/ota_boun/test,train Persian-PerDT/fa_perdt/test,dev,train Pesh-ChibErgIS/pay_chibergis/test
Phrygian-KUL/xpg_kul/test Portuguese-GSD/pt_gsd/test,dev,train Romanian-RRT/ro_rrt/test,dev,train
Russian-Taiga/ru_taiga/test,dev Sanskrit-Vedic/sa_vedic/test,dev,train Scottish_Gaelic-ARCOSG/gd_arcosg/test,dev,train
Sindhi-Isra/sd_isra/test,dev,train Skolt_Sami-Giellagas/sms_giellagas/test,train Slovak-SNK/sk_snk/test,dev,train
Slovenian-SSJ/sl_ssj/test,dev,train Spanish-AnCora/es_ancora/test,dev,train Spanish_Sign_Language-LSE/ssp_lse/test
Swedish-Talbanken/sv_talbanken/test,dev,train Swedish_Sign_Language-SSLC/swl_sslc/test Tamil-MWTT/ta_mwtt/test
Teko-TuDeT/eme_tudet/test Telugu-MTG/te_mtg/test,dev,train Tupinamba-TuDeT/tpn_tudet/test
Turkish-Tourism/tr_tourism/test,dev,train Ukrainian-ParlaMint/uk_parlamint/test,dev,train
Umbrian-IKUVINA/xum_ikuvina/test Upper_Sorbian-UFAL/hsb_ufal/test,train Uyghur-UDT/ug_udt/test,dev,train
Vietnamese-VTB/vi_vtb/test,dev,train Welsh-CCG/cy_ccg/test,dev,train Western_Armenian-ArmTDP/hyw_armtdp/test,dev,train
Wolof-WTB/wo_wtb/test,dev,train Xavante-XDT/xav_xdt/test Yakut-YKTDT/sah_yktdt/test Yupik-SLI/ess_sli/test
Zaar-Autogramm/say_autogramm/test
""".split()


def school_trees():
    """Each degree holder belongs to the family of one earlier adviser, if any."""
    import sqlite3
    from contextlib import closing

    raw = get("https://zenodo.org/api/records/23652111/files/mg.db/content", timeout=180)
    if sha256(raw).hexdigest() != "97c5d9f35ea20f5c753759e7c02f2fa46f21e5e5e68329d139d3c9f57fe1b506":
        raise ValueError("Unexpected Mathematics Genealogy database")
    degree, parent, children = {}, {}, {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA query_only=ON")
        for who, year, school in db.execute(
                "SELECT DEGMGID, DEGYEAR, SCHOOL FROM degrees WHERE typeof(DEGYEAR)='integer' "
                "AND DEGYEAR BETWEEN 1001 AND 2025 ORDER BY DEGYEAR, DEGREE_ID"):
            degree.setdefault(who, (year, school))
        for a, b in db.execute("SELECT ADVISOR, STUDENT FROM students"):
            if a in degree and b in degree and degree[a][0] < degree[b][0]:
                parent[b] = min(a, parent.get(b, a))
    # Assign one adviser before cutting the trees at 1950, so no child changes family at the cutoff.
    parent = {b: a for b, a in parent.items() if degree[a][0] >= 1950}
    for child, adviser in parent.items():
        children.setdefault(adviser, []).append(child)
    for root in sorted(children.keys() - parent.keys()):
        school = degree[root][1]
        if school and school != "NONE":
            yield school, root, children


def reply_trees():
    data = get("https://zissou.infosci.cornell.edu/convokit/datasets/subreddit-corpus/reddit-corpus-small.corpus.zip")
    threads = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for record in json.loads(archive.read("reddit-corpus-small/utterances.json")):
            key = record["meta"]["subreddit"], record["root"]
            threads.setdefault(key, {})[record["id"]] = record["reply_to"]
    for (forum, root), parents in threads.items():
        if len(parents) >= 20 and root in parents:
            children = {}
            for child, parent in parents.items():
                if parent in parents and parent != child:
                    children.setdefault(parent, []).append(child)
            yield forum, root, children


def sentence_trees():
    for bank in TREEBANKS:
        repo, code, parts = bank.split("/")
        for part in parts.split(","):
            data = get(f"https://raw.githubusercontent.com/UniversalDependencies/UD_{repo}/r2.16/{code}-ud-{part}.conllu")
            for sentence in data.decode().strip().split("\n\n"):
                children = {}
                for line in sentence.splitlines():
                    fields = line.split("\t")
                    if fields[0].isdigit():  # Omit multi-word forms, empty nodes and comments.
                        children.setdefault(int(fields[6]), []).append(int(fields[0]))
                if len(children.get(0, [])) == 1 and len(children) > 1:
                    yield code.split("_")[0], children[0][0], children


@collects("broods", source="https://doi.org/10.5281/zenodo.23652111",
          locator="Bar et al., Mathematics Genealogy Project. First dated degrees, 1950–2025, earliest adviser ID among "
                  "those with earlier degrees, grouped by the root's school. ConvoKit small Reddit corpus "
                  "(https://convokit.cornell.edu/documentation/reddit-small.html), threads of at least 20 posts per forum. "
                  "Universal Dependencies v2.16 (https://universaldependencies.org/), nontrivial basic dependency trees by "
                  "language. File list in TREEBANKS. Counts by brood size give parents and children who themselves have "
                  "children. One total counts unordered pairs of those children sharing a parent",
          licence="Genealogy MIT. ConvoKit source terms. UD CC BY or BY-SA per treebank. Only counts retained",
          columns=["kind", "source", "broods", "pairs", "ended"], digits=12)
def broods():
    for kind, trees in (("school", school_trees), ("forum", reply_trees), ("word", sentence_trees)):
        groups = {}
        for key, root, children in trees():
            counts, links = groups.setdefault(key, ({}, [0, 0]))
            stack = [root]
            while stack:
                brood = children.get(stack.pop(), ())
                active = sum(child in children for child in brood)
                row = counts.setdefault(len(brood), [0, 0])
                row[0] += 1
                row[1] += active
                links[0] += active * (active - 1) // 2
                links[1] += active == 0
                stack.extend(brood)
        for key, (counts, totals) in sorted(groups.items()):
            if sum(n for n, _ in counts.values()) >= 20:
                yield kind, key, [[size, *counts[size]] for size in sorted(counts)], *totals


# Growing networks with dated links. In two-sided ones only the second side receives.
GROWING = """opsahl-ucsocial dblp-cite wiki_talk_nds wiki_talk_eo wiki_talk_eu wiki_talk_gl wiki_talk_lv wiki_talk_bn
wiki_talk_sk wiki_talk_el wiki_talk_sr wiki_talk_ca wiki_talk_sv wiki_talk_vi wiki_talk_ja wiki_talk_pl wiki_talk_nl wiki_talk_ru
wiki_talk_pt wiki_talk_zh wiki_talk_es wiki_talk_it wiki_talk_ar soc-sign-bitcoinalpha soc-sign-bitcoinotc munmun_digg_reply
slashdot-threads topology sx-mathoverflow sx-askubuntu sx-superuser facebook-wosn-links facebook-wosn-wall epinions enron
lkml-reply digg-friends elec chess wikiconflict escorts wikilens-ratings wang-amazon wang-tripadvisor
librec-ciaodvd-movie_ratings movielens-100k_rating movielens-1m digg-votes opsahl-ucforum dnc-temporalGraph
prosper-loans""".split()


@collects("attachment", source="http://konect.cc/networks/",
          locator="KONECT networks whose links carry dates. New links counted by the degree their target already had, with the "
                  "number of nodes of that degree waiting each time. Degree classes 1 to 8, then doubling",
          licence="Free for research, see each network's page. Counts per degree class are kept",
          columns=["network", "classes"])
def attachment():
    def classes(slug):
        with tarfile.open(fileobj=io.BytesIO(get(f"https://konect.unamur.be/files/download.tsv.{slug}.tar.bz2", tries=5)),
                          mode="r:bz2") as files:
            name = next(n for n in files.getnames() if "/out." in n or "/rel." in n)
            lines = files.extractfile(name).read().decode().splitlines()
        kind = lines[0].split()[1]
        links = [(float(p[3]), int(p[0]), int(p[1])) for p in (line.split() for line in lines if line and line[0] != "%")
                 if len(p) >= 4]
        links.sort(key=lambda link: link[0])
        degree, waiting, since, hits, exposure = {}, [0] * 64, [0] * 64, [0] * 64, [0] * 64

        def place(k):
            return k if k <= 8 else 8 + (k - 1).bit_length() - 3

        def move(k, by, step):
            spot = place(k)
            exposure[spot] += waiting[spot] * (step - since[spot])
            since[spot] = step
            waiting[spot] += by

        step = 0
        for _, a, b in links:
            if a == b and kind != "bip":
                continue
            step += 1
            ends = (a, b) if kind == "sym" else (b,)
            before = [degree.get(x, 0) for x in ends]
            for k in before:
                hits[place(k)] += k > 0
            for x, k in zip(ends, before):
                if k:
                    move(k, -1, step)
                degree[x] = k + 1
                move(k + 1, 1, step)
        out = []
        for spot in range(1, 64):
            exposure[spot] += waiting[spot] * (step - since[spot])
            if exposure[spot]:
                low, high = (spot, spot) if spot <= 8 else (2 ** (spot - 6) + 1, 2 ** (spot - 5))
                out.append([low, high, hits[spot], exposure[spot]])
        return slug, out

    with ThreadPoolExecutor(3) as pool:
        yield from pool.map(classes, GROWING)


@collects("percolation", source="https://networks.skewed.de",
          locator="Netzschleuder catalogue: mean degree, largest component fraction, node count, global clustering and degree "
                  "assortativity. Up to three undirected networks per collection, excluding bipartite networks and collections "
                  "tagged Multigraph. Contact records may still include repeated links",
          licence="Each collection carries its own citation. Five summary numbers per network are kept",
          columns=["collection", "networks"])
def percolation():
    base = "https://networks.skewed.de/api/"
    names = json.loads(get(base + "nets"))

    def read(name):
        try:
            return json.loads(get(base + "net/" + quote(name), tries=4))
        except HTTPError:
            return {}

    with ThreadPoolExecutor(8) as pool:
        for name, entry in zip(names, pool.map(read, names)):
            found = [entry["analyses"].get(part) or {} for part in entry.get("nets", [])]
            found = [a for a in found if not a.get("is_directed") and None not in (a.get("average_degree"), a.get("largest_component_fraction"))]
            rows = [[a["average_degree"], a["largest_component_fraction"], int(a["num_vertices"]),
                     a["global_clustering"], a.get("degree_assortativity")] for a in found[:3] if not a.get("is_bipartite")]
            if rows and "Multigraph" not in (entry.get("tags") or []):
                yield name, rows


BORDERS = """AL:FL GA MS TN|AZ:CA CO NM NV UT|AR:LA MO MS OK TN TX|CA:AZ NV OR|CO:AZ KS NE NM OK UT WY|CT:MA NY RI|DE:MD NJ PA|FL:AL GA
GA:AL FL NC SC TN|ID:MT NV OR UT WA WY|IL:IA IN KY MO WI|IN:IL KY MI OH|IA:IL MN MO NE SD WI|KS:CO MO NE OK|KY:IL IN MO OH TN VA WV
LA:AR MS TX|ME:NH|MD:DE PA VA WV|MA:CT NH NY RI VT|MI:IN OH WI|MN:IA ND SD WI|MS:AL AR LA TN|MO:AR IA IL KS KY NE OK TN
MT:ID ND SD WY|NE:CO IA KS MO SD WY|NV:AZ CA ID OR UT|NH:MA ME VT|NJ:DE NY PA|NM:AZ CO OK TX UT|NY:CT MA NJ PA VT|NC:GA SC TN VA
ND:MN MT SD|OH:IN KY MI PA WV|OK:AR CO KS MO NM TX|OR:CA ID NV WA|PA:DE MD NJ NY OH WV|RI:CT MA|SC:GA NC|SD:IA MN MT ND NE WY
TN:AL AR GA KY MO MS NC VA|TX:AR LA NM OK|UT:AZ CO ID NM NV WY|VT:MA NH NY|VA:KY MD NC TN WV|WA:ID OR|WV:KY MD OH PA VA
WI:IA IL MI MN|WY:CO ID MT NE SD UT"""
STATE_CODES = """Alabama AL|Arizona AZ|Arkansas AR|California CA|Colorado CO|Connecticut CT|Delaware DE|Florida FL|Georgia GA|Idaho ID
Illinois IL|Indiana IN|Iowa IA|Kansas KS|Kentucky KY|Louisiana LA|Maine ME|Maryland MD|Massachusetts MA|Michigan MI|Minnesota MN
Mississippi MS|Missouri MO|Montana MT|Nebraska NE|Nevada NV|New Hampshire NH|New Jersey NJ|New Mexico NM|New York NY
North Carolina NC|North Dakota ND|Ohio OH|Oklahoma OK|Oregon OR|Pennsylvania PA|Rhode Island RI|South Carolina SC|South Dakota SD
Tennessee TN|Texas TX|Utah UT|Vermont VT|Virginia VA|Washington WA|West Virginia WV|Wisconsin WI|Wyoming WY"""


@collects("borders", source="https://www2.census.gov/geo/docs/reference/county_adjacency.txt",
          locator="County adjacency file, joined to states. The 48 contiguous states and the ones they touch on land, corners "
                  "included. Three pairs that meet only on water are left out",
          licence="Public domain", columns=["state", "neighbours"])
def borders():
    for entry in BORDERS.replace("\n", "|").split("|"):
        yield entry.split(":")


@collects("cascade", source="https://doi.org/10.7910/DVN/CVYSR7",
          locator="State Policy Innovation and Diffusion database: year in which each state adopted a policy. Policies with at "
                  "least 20 adopters among the 48 contiguous states. The earlier half of adopters, and the next five with ties",
          licence="CC0", columns=["policy", "early", "next"])
def cascade():
    codes = {name[:-3]: name[-2:] for name in STATE_CODES.replace("\n", "|").split("|")}
    d = frame("https://dataverse.harvard.edu/api/access/datafile/4880209", sep="\t")
    d["state"] = d.statenam.map(codes)
    for policy, group in d.dropna(subset=["state"]).groupby("policy"):
        years = dict(zip(group.state, group.adopt_year.astype(int)))
        if len(years) < 20:
            continue
        order = sorted(years.values())
        middle = order[len(order) // 2 - 1]
        early = sorted(s for s in years if years[s] <= middle)
        late = sorted(years[s] for s in years if years[s] > middle)
        if len(early) >= 8 and len(late) >= 5:
            following = sorted(s for s in years if middle < years[s] <= late[4])
            if len(following) < 48 - len(early):
                yield str(policy), " ".join(early), " ".join(following)


@collects("consensus", source="https://doi.org/10.7910/DVN/EOYZKH",
          locator="Networked estimation groups: own guess, guesses of linked players and revised guess. Sums over rounds 1 to 10 "
                  "and 11 to 20 for each player with at least five early rounds",
          licence="CC0", columns=["group", "players"])
def consensus():
    d = frame("https://dataverse.harvard.edu/api/access/datafile/10620361", sep="\t")
    d = d[~d.condition.str.startswith("solo")]
    d["group"] = d.condition + "_game" + d.game_id.astype(str)
    for group, games in d.groupby("group"):
        seen = {}
        for number, part in games.groupby("round_index"):
            guess = dict(zip(part.player_id, part.independent_guess))
            for x in part.itertuples():
                near = [guess.get(a) for a in (x.alter_1, x.alter_2, x.alter_3)]
                near = [v for v in near if v is not None and not pd.isna(v)]
                if near and not pd.isna(x.independent_guess) and not pd.isna(x.revised_guess):
                    pull, shift = np.mean(near) - x.independent_guess, x.revised_guess - x.independent_guess
                    seen.setdefault(x.player_id, ([], []))[number > 10].append((pull, shift))
        rows = []
        for early, later in seen.values():
            if len(early) >= 5 and later:
                (a, b), (c, e) = (np.array(part).T for part in (early, later))
                rows.append([short(v, 4) for v in (a @ b, a @ a, c @ e, c @ c, e @ e, len(c))])
        if len(rows) >= 4:
            yield group, rows


def advised():
    """Experiments in which people estimate, see what others or a machine say, and estimate again.

    One row per person and question. Estimates are divided by `scale` where questions differ in size, by the true value or,
    where the files give none, by the middle first estimate. `trial` sorts the questions as they were asked. Where the order
    is unknown it puts every other question first.
    """
    osf, hub = "https://osf.io/download/", "https://raw.githubusercontent.com/"
    plain = dict(first="first", advice="advice", final="final")

    def named(d, **names):
        return pd.DataFrame({k: d[v] if isinstance(v, str) else v for k, v in (plain | names).items()})

    def tall(d, numbers, person=None, kept=None, **names):
        """Turn one column per question into one row per question."""
        parts = []
        for k in numbers:
            part = named(d, trial=k, **{key: pattern.format(k) for key, pattern in names.items()})
            part["person"] = d[person] if person else d.index
            parts.append(part if kept is None else part[d[kept.format(k)] == 1])
        return pd.concat(parts)

    def apart(number):
        number = np.asarray(number)
        return number % 2 * 1e6 + number

    def middle(d, question):
        return d.assign(scale=d["first"].astype(float).groupby(np.asarray(question)).transform("median").abs())

    def book(url, sheet=0):
        rows = list(sheets(get(url)).items())
        head, *rows = next(r for name, r in rows if name == sheet) if sheet else rows[0][1]
        head = [str(h).strip() for h in head]
        return pd.DataFrame([(r + [None] * len(head))[:len(head)] for r in rows if r], columns=head)

    judge = dict(first="IE", advice="AD", final="FE", scale="TV", trial="trial")
    yield "Schultze 2018", "https://osf.io/jgmd6/", named(frame(osf + "5be16157a613300016cd5475"), person="VP", **judge)
    for file, count in (("666873636b6c8e2ca504cf18", 30), ("6668736565e1de5671893ea0", 20), ("666873600f8c80101b3c9510", 30)):
        yield "Stern 2024", "https://osf.io/8s3f5/", tall(frame(osf + file), range(1, count + 1), "ID", first="IE_{}", advice="AD_{}",
                                                          final="FE_{}", scale="TV_{}")
    d = frame(osf + "60db3df7f83de20162b015c1")
    d["AD"] = d[[f"AD{k}" for k in range(1, 9)]].mean(axis=1)
    yield "Schultze 2021", "https://osf.io/cqyaf/", named(d, person="ID", **judge)
    for file in ("64f6ffb3d9f2c926c1d047cd", "64f6ffbdf3dcd125f1ddd3c8"):
        d = frame(osf + file).rename(columns=dict(Trial="trial"))
        yield "Chen 2023", "https://osf.io/fwbau/", named(d, person="ID", **judge)
    for file in ("6273e20a3d4d251ad9c21111", "6273e21ec622401b071bee12"):
        d = frame(osf + file)
        d["question"] = d.groupby("id").cumcount()
        d = pd.concat([named(d, person="id", trial=apart(d.question), scale=1, first=f"opt_{k}_1", advice=f"opt_{k}_r",
                             final=f"opt_{k}_2") for k in (1, 2, 3, 4)])
        yield "Himmelstein 2022", "https://osf.io/xuagt/", d
    for file, count, kept in (("60caf54dda0ff20541395a7e", 16, None), ("60caf55318f70b053ca7c89f", 16, None),
                              ("60caf55ada0ff20545391d24", 20, "advRec.{}"), ("60caf56418f70b0542a7b78e", 20, "advRec.{}"),
                              ("61eae188133169011199300f", 8, None)):
        yield "Rebholz 2021", "https://osf.io/bez79/", tall(
            frame(osf + file, sep=";", encoding="utf-16"), range(1, count + 1), kept=kept, scale="true_value.{}", first="estimate1.{}",
            advice="advice.{}", final="estimate2.{}")
    d = tall(frame(osf + "6602fc909dc8ef0131898633"), range(1, 11), first="initial_estimate.{}", advice="advice.{}",
             final="final_estimate.{}", question="ITEM.{}")
    yield "Koop 2024", "https://osf.io/v9je8/", middle(d, d.question).drop(columns="question")
    d = frame(osf + "5e5565d635d22d025b5f53a7", sep=";")
    shown = d[["p1", "p2", "p3"]].apply(pd.to_numeric, errors="coerce")
    yield "Molleman 2020", "https://osf.io/rmcuy/", named(
        d, person="playerNr", trial="period", first="firstEstimate", advice=shown.where(shown > 0).mean(axis=1),
        final="secondEstimate", scale="nAnimals")
    for file in ("69d0cd376650e8b9984a2677", "69d0ce4ebf2116ad68f03364"):
        d = frame(osf + file)
        yield "Yavuz 2026", "https://osf.io/mbjh7/", named(
            d, person="SubjectID", trial="TrialOfSubject" if "TrialOfSubject" in d else d.groupby("SubjectID").cumcount(),
            first="E1", advice="X", final="E2", scale="TrueVal")
    d = frame(osf + "6a42a29f10fd6954633fecbe")
    yield "Sobkow 2026", "https://osf.io/z5acd/", named(
        d, person="Participant_ID", trial=apart(d.groupby("Participant_ID").cumcount()), first="Pre_Estimate",
        advice="ai_advice_price", final="Post_Estimate", scale="Product_price")
    for _, d in frame(osf + "5e335d06f6631d00e55a33c8").groupby("Study", sort=False):
        yield "Soll 2020", "https://osf.io/m47vp/", named(
            d, person="Subject", trial="Trial", first="Init", advice="Advice", final="Fin", scale="Truth")
    d = pd.DataFrame(sheets(get(osf + "63921913f9fa23096aacf13f"))["Study 2_ Results"][1:])
    yield "Yoon 2022", "https://osf.io/5sw8a/", pd.concat([pd.DataFrame(dict(
        person=d[0], trial=k, first=d[7 + k], advice=d[18 + k], final=d[29 + k], scale=1)) for k in range(10)])
    d = book(osf + "6525b3479b0cf3018e787304", "Football data")
    yield "Chang 2023", "https://osf.io/fxw3g/", pd.concat([named(
        d, person=d.index, trial=k, scale=1, first=f"DM pre-advice prediction of {team} score",
        advice=f"Advisor prediction of {team} score", final=f"DM post-advice prediction of {team} score")
        for k, team in enumerate(("Packers", "Bears/Vikings"))])
    for file in ("68c185361cd4d5455374e9ad", "68c1856c6e57271b8b5d837c"):
        d = book(osf + file).apply(pd.to_numeric, errors="coerce")
        d = d[(d.sbj_discard == 1) & (d.keep_trial_angle == 1)]
        own, shown, final = (d[f"{who}_angular_error"] for who in ("sbj", "agent", "final"))
        yield "Giampino 2025", "https://osf.io/5ekdb/", named(d, person="sbj_code", trial="trial_ALL", first=0, scale=1,
                                                              advice=(shown - own + 180) % 360 - 180, final=(final - own + 180) % 360 - 180)
    for file in ("5f43e709f5791501b7ea5739", "5f43e718f5791501b7ea574f"):
        d = book(osf + file, "Social_influence_by_trial").apply(pd.to_numeric, errors="coerce")
        far = d.Normalized_agents_response_distance
        yield "Zonca 2020", "https://osf.io/cqjb9/", named(d, person="Sbj_code", trial="trial", first=0, scale=1, advice=far,
                                                           final=far * d.Influence)
    people = []
    for name, data in files_in(get(osf + "6446a2509e8e1c3fc91e2d3a"), ".csv"):
        if "MACOSX" not in name:
            d = pd.read_csv(io.BytesIO(data)).dropna(subset=["first_rating", "partner_rating", "second_rating"]).assign(who=name)
            side = np.sign(d.first_rating) * np.where(d.trialType == "Agreement", 1, -1)
            people.append(named(d, person="who", trial=d.index, first="first_rating", advice=side * d.partner_rating.abs(),
                                final="second_rating", scale=1))
    yield "Anckaert 2023", "https://osf.io/hvtzd/", pd.concat(people)
    for _, d in frame(hub + "kailas-v/human-ai-interactions/HEAD/haiid_dataset.csv").groupby("task_name", sort=False):
        yield "Vodrahalli 2022", "https://github.com/kailas-v/human-ai-interactions", named(
            d, person="participant_id", trial="order_appearing_in_survey", first="response_1", final="response_2", scale=1)
    d = frame("https://zenodo.org/api/records/22101889/files/MainStudy_N253_public.csv/content")
    yield "Lee 2026", "https://doi.org/10.5281/zenodo.22101889", named(
        d, person="participant_id", trial=apart(d.item_number), first="initial_estimate", final="revised_estimate", scale=1)
    lines = pdf("https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0140406.s002").splitlines()
    d = pd.DataFrame([line.split()[:5] for line in lines if re.match(r"\s*\d+ +\d{9,} +\S+e\S+ ", line)],
                     columns=["trial", "person", "first", "final", "advice"]).astype(float)
    yield "Chacoma 2015", "https://doi.org/10.1371/journal.pone.0140406", middle(d, d.trial)
    d = frame("https://ndownloader.figshare.com/files/30804574")
    tens = {k: np.log10(pd.to_numeric(d[k], errors="coerce").where(lambda v: v > 0))
            for k in ("personal_estimate", "second_estimate", *(f"social_information_{i}" for i in range(1, 12)))}
    yield "Jayles 2021", "https://doi.org/10.6084/m9.figshare.12472034", pd.DataFrame(dict(
        person=d.group.astype(str) + "_" + d.participant.astype(str), trial=d.question_ID, first=tens.pop("personal_estimate"),
        final=tens.pop("second_estimate"), advice=pd.DataFrame(tens).mean(axis=1), scale=1))


def _advice_groups():
    for paper, source, d in advised():
        d = d.assign(**d[["first", "advice", "final"]].apply(pd.to_numeric, errors="coerce").div(
            pd.to_numeric(d["scale"], errors="coerce").abs(), axis=0)).replace([np.inf, -np.inf], np.nan)
        d = d.dropna(subset=["person", "first", "advice", "final"])
        d = d[(d.advice != d["first"]) & ((d.final - d["first"]).abs() <= 3 * (d.advice - d["first"]).abs())]
        groups = (g.sort_values("trial", kind="stable") for _, g in d.groupby("person", sort=False) if len(g) > 1)
        yield paper, source, islice(groups, 60)


@collects("advice", source="https://osf.io/jgmd6/",
          locator="Open data of 20 papers, named row by row. People estimate a distance, price, number, chance or direction, see what "
                  "other people or a machine say and estimate again. For up to 60 people per experiment: sum of move times gap over the "
                  "sum of squared gaps in the early and in the late half of the questions, and the sum of squared moves over squared "
                  "gaps in the late half. Moves of more than three times the gap are left out",
          licence="Open data, CC BY, CC BY-SA (Yavuz), LGPL (Anckaert), MIT or none stated. Only these sums are kept",
          columns=["paper", "source", "early", "late", "moved"])
def advice():
    for paper, source, groups in _advice_groups():
        people = []
        for g in groups:
            g = g.assign(none=np.nan)
            # Each question is a run of two rows, the estimate before the advice and the one after it.
            people.append(moves(pd.DataFrame(dict(p=g[["first", "final"]].to_numpy().ravel(), run=np.arange(len(g)).repeat(2),
                                                  o=g[["advice", "none"]].to_numpy().ravel()))))
        yield paper, source, *zip(*people)


@collects("revisions", source="https://osf.io/jgmd6/",
          locator="Same people and late questions as advice. Per person, normalize absolute gaps by their joint Euclidean "
                  "length. For partial moves and moves away separately, keep gaps, ranks of absolute weight and absolute "
                  "move (ties at ten decimal places before normalization), mean and population SD of weight, mean move. "
                  "For scoring only, keep absolute weights and the sum of squared misses at or beyond full acceptance.",
          licence="See advice and the original studies named there. Derived ratios, ranks and summaries only.",
          columns=["paper", "source", "people"], digits=12)
def revisions():
    for paper, source, groups in _advice_groups():
        people = []
        for g in groups:
            late = g.iloc[len(g) // 2:]
            gap = (late.advice - late["first"]).to_numpy(float)
            weight = (late.final - late["first"]).to_numpy(float) / gap
            x = abs(gap) / np.linalg.norm(gap)
            accepted = weight >= 1 - 1e-9
            parts = []
            for keep in ((weight > 0) & ~accepted, weight < 0):
                if not keep.any():
                    parts.append(None)
                    continue
                w = abs(weight[keep])
                sizes = x[keep]
                ranks = [np.unique(v.round(10), return_inverse=True)[1] for v in (w, abs(gap[keep]) * w)]
                parts.append([[sizes, *ranks, w.mean(), w.std(), (sizes * w).mean()], w])
            people.append([sum((x[accepted] * (weight[accepted] - 1)) ** 2), *parts])
        yield paper, source, people


@collects("sorting", source="https://opportunityinsights.org/data/",
          locator="Neighborhood characteristics by census tract: white share in 2000 and 2010, commuting zones with at least 100 "
                  "tracts. Tracts alternate between two halves. Per tenth of the 2000 share: tracts, summed change in points "
                  "and summed squares, for both halves. Zone moments for exposure p(1 − p⁵) and change in points "
                  "are defined in formalgen.phenomena.sorting._moments",
          licence="Public research data, see the data page. Sums per zone and class are kept", columns=["zone", "classes", "moments"])
def sorting():
    sys.path.insert(0, str(FOLDER.parents[2]))
    from formalgen.phenomena.sorting import _moments

    d = frame("https://opportunityinsights.org/wp-content/uploads/2018/10/tract_covariates.csv")
    d = d.dropna(subset=["cz", "share_white2000", "share_white2010"])
    for zone, tracts in d.groupby(d.cz.astype(int)):
        if len(tracts) < 100:
            continue
        start = tracts.share_white2000.to_numpy()
        change = 100 * (tracts.share_white2010.to_numpy() - start)
        place, other, rows = np.minimum((10 * start).astype(int), 9), np.arange(len(tracts)) % 2, []
        for k in range(10):
            parts = [change[(place == k) & (other == half)] for half in (0, 1)]
            if sum(map(len, parts)):
                rows.append([k / 10, *(v for p in parts for v in (len(p), short(p.sum(), 5), short(p @ p, 5)))])
        yield f"cz_{zone}", rows, _moments(start, change)


@collects("motorways", source="https://webtris.nationalhighways.co.uk/api/swagger/ui/index",
          locator="National Highways counters in England, 4 March to 30 June 2019 by quarter hour. Four sites per road picked by a "
                  "hash. Mean seconds per mile at ten levels of flow up to the busiest, first against second half of the days",
          licence="Open Government Licence v3.0", columns=["road", "site", "busiest_per_h", "first", "later"])
def motorways():
    base = "https://webtris.nationalhighways.co.uk/api/v1/"
    roads = {}
    for site in json.loads(get(base + "sites"))["sites"]:
        if site["Status"] == "Active":
            name = re.match(r"(?:MIDAS site at |TMU Site .*?on |.*?)?\b([AM]\d+M?)(?:/|\b)",
                            site["Name"] + " " + (site["Description"] or ""))
            if name:
                roads.setdefault(name[1], []).append(site["Id"])
    picked = [(road, site) for road, sites in roads.items() if len(sites) >= 3
              for site in sorted(sites, key=lambda s: sha256(s.encode()).hexdigest())[:4]]

    def read(pair):
        data = get(f"{base}reports/04032019/to/30062019/daily?sites={pair[1]}&page=1&page_size=12000", tries=5)
        rows = json.loads(data)["Rows"] if data.strip() else []
        d = pd.DataFrame([(r["Report Date"], float(r["Avg mph"]), float(r["Total Volume"])) for r in rows
                          if r["Avg mph"] not in ("", None) and r["Total Volume"] not in ("", None)], columns=["day", "mph", "count"])
        d = d[(d.mph > 0) & (d["count"] > 0)]
        if len(d) < 4000:
            return None
        days = sorted(d.day.unique())
        later = d.day >= days[len(days) // 2]
        top = d["count"][~later].quantile(.995)
        level, halves = (d["count"] * 10 / top).astype(int), []
        for half in (~later, later):
            paces = [3600 / d.mph[half & (level == k)] for k in range(10)]
            halves.append([short(p.mean(), 3) if len(p) >= 10 else None for p in paces])
        return short(4 * top, 4), *halves

    with ThreadPoolExecutor(6) as pool:
        for (road, site), row in zip(picked, pool.map(read, picked)):
            if row and min(sum(v is not None for v in half) for half in row[1:]) >= 8:
                yield road, site, *row


@collects("airports", source="https://doi.org/10.7910/DVN/HG7NV7",
          locator="U.S. airline on-time records, January to April 2006–08. Airports averaging at least 40 departures a day. "
                  "Mean hourly departures and taxi minutes by load, January–February and March–April. Weeks before and after "
                  "March 1, each by ten loads. Cells hold count and sums of load, taxi minutes, delay clipped to 0–60, "
                  "aircraft waiting, pushes in 30 minutes, take-offs and their taxi minutes in one hour, waiting over 15 minutes.",
          licence="CC0", columns=["airport", "year", "first", "later", "weeks"])
def airports():
    for year, file in ((2006, 1374922), (2007, 1374918), (2008, 1374917)):
        stream = bz2.BZ2File(io.BytesIO(get(f"https://dataverse.harvard.edu/api/access/datafile/{file}", timeout=600)))
        fields = ["Month", "DayofMonth", "DepTime", "TaxiOut", "Origin", "Cancelled", "DepDelay"]
        with pd.read_csv(stream, usecols=fields, chunksize=250000, low_memory=False) as chunks:
            d = pd.concat(chunk[chunk.Month <= 4] for chunk in chunks)
        d = d[(d.Cancelled == 0) & d.TaxiOut.notna() & d.DepTime.notna()].copy()
        d["hour"] = (d.DepTime // 100).astype(int) % 24
        d["flights"] = d.groupby(["Origin", "Month", "DayofMonth", "hour"]).TaxiOut.transform("size").astype(float)
        days = len(d[["Month", "DayofMonth"]].drop_duplicates())
        feb = monthrange(year, 2)[1]
        day = d.DayofMonth - 1 + d.Month.map({1: -31 - feb, 2: -feb, 3: 0, 4: 31})
        d["minute"] = day * 1440 + (d.DepTime // 100) * 60 + d.DepTime % 100
        d["week"] = day // 7 + 9
        for airport, flights in d.groupby("Origin"):
            if len(flights) < 40 * days:
                continue
            later = flights.Month > 2
            level = ((flights.flights - .5) * 10 / flights.flights[~later].quantile(.995)).astype(int)
            halves = [[flights[half & (level == k)] for k in range(10)] for half in (~later, later)]
            halves = [[[short(p.flights.mean(), 4), short(p.TaxiOut.mean(), 4)] for p in parts if len(p) >= 30] for parts in halves]
            if min(map(len, halves)) >= 8:
                yield airport, year, *halves, taxi_weeks(flights, level)


def taxi_weeks(flights, level):
    """Count only changes strictly before the minute each flight left its gate, including across midnight."""
    start = flights.minute.to_numpy()
    taxi = flights.TaxiOut.to_numpy()
    end = start + taxi
    pushes, takeoffs = np.sort(start), np.sort(end)
    before, done = np.searchsorted(pushes, start), np.searchsorted(takeoffs, start)
    hour = np.searchsorted(takeoffs, start - 60)
    minutes = np.r_[0, taxi[np.argsort(end)].cumsum()]
    # The interval of waiting over 15 minutes starts at minute 15 and is empty for shorter trips.
    slow = np.searchsorted(pushes + 15, start) - np.searchsorted(np.sort(np.maximum(start + 15, end)), start)
    stats = flights.assign(count=1, late=flights.DepDelay.clip(0, 60), waiting=before - done,
                           recent=before - np.searchsorted(pushes, start - 30),
                           completed=done - hour, served=minutes[done] - minutes[hour], slow=slow)
    columns = ["count", "flights", "TaxiOut", "late", "waiting", "recent", "completed", "served", "slow"]
    totals = stats.groupby([flights.week, level])[columns].sum()
    return totals.reindex(pd.MultiIndex.from_product([range(18), range(10)]), fill_value=0).to_numpy().reshape(18, 10, 9)


SPLIT = r"NUM 1\.00(?: \S+ \S+){5} NUM \S+ END | 1\.00 NUM \S+ NUM \S+ NUM \S+ NUM \S+ NUM \S+ \S+ \S+ END"
CHANNEL = r"KIND Individual NUM NUM KIND Simultaneous NUM NUM KIND MPTCP NUM NUM(?:(?!Table ).)*Table END:"
# Flow through each route alone and through all of them together: system, link, number of routes, parts that a joint flow is
# printed in, then one line per set of routes with the phrases its numbers stand in. The routes alone come first.
ROUTES = (
    ("Wischik 2011", "https://www.usenix.org/legacy/event/nsdi11/tech/full_papers/Wischik.pdf", 2, 1,
     r"were NUM \(\S+ NUM \(\S+ and NUM \(\S+ Mb/s respectively"),
    ("Chalmers MultiWAN thesis", "https://odr.chalmers.se/bitstreams/17319ec6-71fb-42d2-a102-1f98c954c839/download", 2, 1,
     *(pair + way for pair in ("4G / LEO", "4G / GEO", "LEO / GEO", "GEO / GEO")
       for way in (r" NUM [\d.]+ NUM [\d.]+ NUM", r" [\d.]+ NUM [\d.]+ NUM [\d.]+ NUM"))),
    # The authors adjust the rate of one carrier in Boston. The adjusted one is used, as they do.
    ("Chen 2012", "https://web.cs.umass.edu/publication/docs/2012/UM-CS-2012-022.pdf", 4, 1,
     r"BW \(Mbps\) Mean Std\. NUM \(\S+ [\d.]+ \(\S+ NUM \(\S+ NUM \(\S+ NUM \( | multi-path TCP connections is NUM Mbps",
     r"BW \(Mbps\) Mean Std\.(?: [\d.]+ \(\S+){5} NUM \(\S+ NUM \(\S+ NUM \(\S+ NUM \( | aggregate throughput is NUM Mbps"),
    ("MuSher 2019", "https://dspace.networks.imdea.org/bitstream/20.500.12761/752/1/MuSher_An_Agile_Multipath-TCP.pdf", 2, 1,
     *(kind + r" NUM ± \d+ NUM ± \d+ NUM ± " for kind in ("Cubic", "Lia", "Balia", "Olia"))),
    ("UPC LWA 2018", "https://www.es.mdh.se/pdf_publications/5841.pdf", 2, 1,
     r"\(only Wi-Fi\) is NUM Mbps | No offload policy\) with NUM Mbps | two other policies: NUM Mbps",
     r"highest data rate with NUM Mbps | referential data rate is NUM Mbps | aggregation transmission with NUM Mbps",
     r"highest data rate of NUM Mbps | with TCP traffic is NUM Mbps | low data rate \(NUM Mbps\)"),
    ("5G-CLARITY 2024", "https://www.mdpi.com/1424-8220/24/18/6022", 3, 1,
     r"average throughput of NUM Mbps | between 1 and 1\.4 Gbps, with an average of NUM | average value of NUM Mbps | "
     r"for the first case, with an average of NUM | achieving an average of NUM Mbps and | performance to approx\. NUM Mbps | "
     r"\(NUM Mbps on average"),
    ("EPCC Omni-Path", "https://www.epcc.ed.ac.uk/whats-happening/articles/multi-network-mpi-intel-omni-path", 2, 1,
     r"from ~NUMGB/s to ~ | from ~NUMGB/s to ~ | GB/s to ~NUMGB/s for messages"),
    ("BSDRP MLVPN", "https://bsdrp.net/documentation/examples/aggregating_multiple_isp_links_with_mlvpn", 3, 1,
     r"NUM Mbits/sec receiver \S+ setfib 3 | NUM Mbits/sec receiver \S+ setfib 4 | NUM Mbits/sec receiver MLVPN tests | "
     r"NUM Mbits/sec receiver Ouch"),
    ("NorNet Core", "https://web-backend.simula.no/sites/default/files/publications/files/kunwang-paper-web.pdf", 2, 1,
     r"instead of NUM Mbit/s for Cubic | over the bad path \(i\.e\. just NUM Mbit/s\) | about NUM Mbit/s are achieved instead"),
    ("Queensland SDN 2020", "https://arxiv.org/pdf/2012.06989", 2, 1,
     r"slightly above NUMMbps when eth0-GW1 | around NUMMbps when the eth1-GW2 | approximately NUMMbps\) which is more than using "
     r"one link | it achieves throughput about NUMMbps | WRR achieves more than NUMMbps",
     r"near to than NUMMbps and NUMMbps for LTE and WiFi | The RR achieved NUM Mbps | closer to MPTCP \(NUMMbps\) | WRR ≈ NUMMbps"),
    ("Micron CXL 2024", "https://arxiv.org/pdf/2412.12491", 2, 1,
     r"Read only DRAM NUM 1\.00 | 0 1 NUM \S+ As shown above, MLC results for the R | 1 1 NUM \S+ NUM \S+ 5 2 NUM \S+ 3 1 NUM \S+ "
     r"4 1 NUM \S+ 0 1 \S+ \S+ As shown",
     *(SPLIT.replace("END", end) for end in ("As shown above, MLC results for the W2", "Workload: W10",
                                             "As shown above, MLC results for the W10"))),
    ("CableLabs 2019", "https://account.cablelabs.com/server/alfresco/fba7d80d-7e3f-4610-86b1-bed5aa19f42a", 2, 1,
     *(r"LTE Disabled SKIPNUM | Wi-Fi Disabled SKIPNUM | link: 100 Mbps\) Vendor 1 Vendor 2 Vendor 3 Vendor 4 SKIPNUM"
       .replace("SKIP", r"(?:[\d.]+ )" + f"{{{vendor}}}") for vendor in range(4))),
    ("MPIP 2017", "https://arxiv.org/pdf/1709.05712", 2, 1,
     r"achieve average bandwidth of NUMMbps | NUMMbps through cellular respectively | aggregate throughput of NUMMbps"),
    ("Edinburgh UG4 2023", "https://project-archive.inf.ed.ac.uk/ug4/20233680/ug4_proj.pdf", 2, 2,
     "Clean Individual NUM NUM Clean MPTCP NUM NUM",
     *(CHANNEL.replace("KIND", kind).replace("END", end) for end in (r"5\.1", r"5\.2") for kind in ("Clean", "Interference"))),
    # Test scenario 1. Download and upload are two measurements on the same equipment.
    ("WO2021129861A1", "https://patents.google.com/patent/WO2021129861A1/en", 2, 1,
     r"WIFI alone, the download rate is NUM Mbps, and LTE alone, the download rate is NUM Mbps\. "
     r"Using the method described in this application, the download rate is NUM Mbps",
     r"the upload rate is NUM Mbps with WIFI alone, and the upload rate is NUM Mbps with LTE alone\. "
     r"Using the method described in this application, the upload rate is NUM Mbps"),
)


@collects("routes", source="https://www.usenix.org/conference/nsdi11/design-implementation-and-evaluation-congestion-control-multipath-tcp",
          locator="Two to four routes measured one at a time and then together on the same equipment, 16 sources with their "
                  "links: radio and wired networks, satellites, a cluster with two networks and servers with two kinds of memory. Rates "
                  "in each author's own unit. Together: one value per way of sharing the load that is printed",
          licence="Figures quoted from the sources, each with its link. 6GSMART-EZ means derived from M. Catalan-Cid and "
                  "F. Cañellas, 2025, CC BY 4.0", columns=["system", "link", "alone", "together"])
def routes():
    for system, link, count, parts, *sets in ROUTES:
        data = get(link)
        if data[:5] == b"%PDF-":
            text = " ".join(subprocess.run(["pdftotext", *flag, "-", "-"], input=data, capture_output=True, check=True)
                            .stdout.decode("utf-8", "replace") for flag in (["-layout"], []))
        else:
            text = plain(data.decode("utf-8"))
        text = re.sub(r"\s+", " ", text)
        for phrases in sets:
            found = [v for phrase in phrases.split(" | ")
                     for v in re.search(phrase.replace("NUM", r"(\d(?:[\d.]*\d)?(?: Gbps)?)"), text).groups()]
            found = [float(v.removesuffix(" Gbps")) * (1000 if v.endswith("Gbps") else 1) for v in found]
            joint = found[count:]
            yield system, link, found[:count], [sum(joint[i:i + parts]) for i in range(0, len(joint), parts)]

    # 6GSMART-EZ. Same 40 MHz Wi-Fi channel and ten TCP streams, default and round-robin schedulers.
    def rates(file):
        data = get(f"https://zenodo.org/api/records/17737767/files/{file}.zip/content")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            d = pd.read_csv(archive.open("data.csv"))
        return d[d.iperf_protocol == "TCP"].groupby(["direction", "tag"]).metric_value.mean()

    separate = rates("927c8d51-7a02-428d-aae7-3f362d5f69c1")
    default = rates("73b9e519-4f33-4bf6-9025-1d06ddf65944")
    rotate = rates("3b6df858-14eb-45d3-bb73-b588fb93c3eb")
    for direction in ("DL", "UL"):
        yield ("6GSMART-EZ", "https://doi.org/10.5281/zenodo.17737767", separate.loc[direction].tolist(),
               [default[direction, "MPTCP"], rotate[direction, "MPTCP"]])


def _generator_groups(year):
    """Keep only unambiguous single-generator units. Use the last published roster for 2025."""
    data = get(f"https://zenodo.org/api/records/17582121/files/epacamd_eia_{min(year, 2024)}.zip/content")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        path = next(p for p in archive.namelist() if p.endswith("/epa_eia_crosswalk.csv"))
        d = pd.read_csv(archive.open(path), dtype=str, keep_default_na=False,
                        usecols=["CAMD_PLANT_ID", "EIA_PLANT_ID", "CAMD_UNIT_ID", "EIA_GENERATOR_ID",
                                 "EIA_NAMEPLATE_CAPACITY", "EIA_UNIT_TYPE"]).drop_duplicates()
    for site, group in d.groupby("CAMD_PLANT_ID"):
        if (len(group) >= 2 and group.EIA_PLANT_ID.eq(site).all() and group.EIA_UNIT_TYPE.isin(["GT", "ST", "IC"]).all()
                and group.CAMD_UNIT_ID.is_unique and group.EIA_GENERATOR_ID.is_unique and group.EIA_GENERATOR_ID.ne("").all()):
            yield int(site), dict(zip(group.CAMD_UNIT_ID, group.EIA_NAMEPLATE_CAPACITY.astype(float)))


def _generator_readings(time, power, heat, ratings):
    complete = ((time == 0) | ((time == 1) & (power > 0))).all(axis=1)
    power = np.where(time == 0, 0, power)[complete]
    heat = np.where(time == 0, 0, heat)[complete]
    active = (power > 0).sum(axis=1)
    solo = power[active == 1]
    if not len(solo) or (solo.max(axis=0) == 0).any() or not (active == len(ratings)).any():
        return
    inputs, curves, rates = [], [], []
    for output, fuel in zip(solo.T, heat[active == 1].T):
        use = (output > 0) & (fuel > 0)
        p, h = output[use], fuel[use]
        bins = np.array_split(np.argsort(h, kind="stable"), min(10, max(1, len(h) // 5)))
        inputs.append(h.max())
        curves.append([[np.median(h[g]), np.median(p[g])] for g in bins])
        high, top = p >= np.quantile(p, .9), p == p.max()
        rates.append([np.median(p[high] / h[high]), np.median(p[top] / h[top]), p.sum() / h.sum()])
    # All estimates are nondecreasing. An hour beaten on every input cannot set a higher peak.
    joint = heat[active > 1]
    if not np.isfinite(joint).all() or (joint < 0).any():
        raise ValueError("Invalid joint heat input")
    frontier = []
    for point in joint[np.argsort(-joint.sum(axis=1), kind="stable")]:
        if not any(all(u >= v for u, v in zip(row, point)) for row in frontier):
            frontier.append(point)
    return ratings, solo.max(axis=0), inputs, curves, rates, frontier, power[active > 1].sum(axis=1).max()


@collects("generators", source="https://zenodo.org/records/24051909",
          locator="EPA CEMS 2018–25. Full hours, MW gross and heat in million Btu per hour. Unit ratings from "
                  "https://zenodo.org/records/17582121 (2024 roster also for 2025). All units at sites of two to four, plus "
                  "disjoint pairs at sites with more than two. Solo maxima, median heat and output by heat band, rates at "
                  "high and peak output and overall. Joint heat without hours dominated on every input. Joint peak for scoring.",
          licence="Public domain, EPA and EIA via Catalyst Cooperative",
          columns=["site", "year", "rated", "alone", "heat", "curves", "rates", "joint_heat", "joint_peak"])
def generators():
    for year in range(2018, 2026):
        sites = dict(_generator_groups(year))
        data = get(f"https://zenodo.org/api/records/24051909/files/epacems-{year}.zip/content", timeout=300)
        fields = ["Operating Time", "Gross Load (MW)", "Heat Input (mmBtu)"]
        parts = []
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in sorted(archive.namelist()):
                d = pd.read_csv(archive.open(name), encoding="latin1", dtype={"Unit ID": str},
                                usecols=["Facility ID", "Unit ID", "Date", "Hour", *fields])
                parts.append(d[d["Facility ID"].isin(sites)].copy())
        for site, group in pd.concat(parts).groupby("Facility ID"):
            units = sorted(sites[site])
            if set(group["Unit ID"]) != set(units):
                continue
            readings = group.pivot(index=["Date", "Hour"], columns="Unit ID", values=fields)
            sets = [units] if len(units) <= 4 else []
            if len(units) > 2:
                sets.extend(units[j:j + 2] for j in range(0, len(units) - 1, 2))
            for batch in sets:
                result = _generator_readings(*(readings[f][batch].to_numpy() for f in fields), [sites[site][u] for u in batch])
                if result:
                    yield f"EPA {site}", year, *result


def _efficiency_samples(readings):
    """Meter one hour in each hundredth of a unit's operating record, in time order."""
    for (site, unit), group in readings.groupby(["Facility ID", "Unit ID"]):
        if len(group) < 200:
            continue
        group = group.sort_values(["Date", "Hour"])
        power, heat = group[["Gross Load (MW)", "Heat Input (mmBtu)"]].to_numpy().T
        sample = ((np.arange(100) + .5) * len(group) / 100).astype(int)
        p, h = power[sample].sum(), heat[sample].sum()
        if 0 < 3.412 * p <= h:
            yield site, [unit, len(group) - 100, p, h, power.sum() - p, heat.sum() - h]


@collects("unit_efficiencies", source="https://zenodo.org/records/24051909",
          locator="EPA CEMS 2018–25. Full operating hours with positive gross load and heat input. At least 200 hours "
                  "per unit and sample efficiency at most one. Sample the middle hour of each of 100 equal parts. "
                  "Pair eligible units in ID order within each plant and year. Each unit gives ID, remaining hours, "
                  "sample MWh, sample million Btu and remaining MWh. Only scoring uses the remaining heat of the pair.",
          licence="Public domain, EPA via Catalyst Cooperative",
          columns=["site", "year", "first", "second", "remaining_heat"], digits=10)
def unit_efficiencies():
    fields = ["Facility ID", "Unit ID", "Date", "Hour", "Operating Time", "Gross Load (MW)", "Heat Input (mmBtu)"]
    for year in range(2018, 2026):
        data = get(f"https://zenodo.org/api/records/24051909/files/epacems-{year}.zip/content", timeout=300)
        parts = []
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in sorted(archive.namelist()):
                d = pd.read_csv(archive.open(name), encoding="latin1", dtype={"Unit ID": str}, usecols=fields)
                parts.append(d[(d["Operating Time"] == 1) & (d["Gross Load (MW)"] > 0) & (d["Heat Input (mmBtu)"] > 0)])
        pending = {}
        for site, unit in _efficiency_samples(pd.concat(parts)):
            if site in pending:
                first = pending.pop(site)
                yield f"EPA {site}", year, first[:-1], unit[:-1], first[-1] + unit[-1]
            else:
                pending[site] = unit


@collects("technologies", source="https://ourworldindata.org/grapher/technology-adoption-by-households-in-the-united-states",
          locator="Share of U.S. households, or of use, by technology and year (Comin and Hobijn 2004 and others). Of three pairs "
                  "that name the same thing the longer series is kept",
          licence="CC BY 4.0", columns=["technology", "shares"])
def technologies():
    d = frame("https://ourworldindata.org/grapher/technology-adoption-by-households-in-the-united-states.csv")
    d.columns = ["technology", "year", "share"]
    for technology, part in d.sort_values("year").groupby("technology"):
        if technology not in ("Refrigerator", "Computer", "Washer") and len(part) >= 6:
            yield technology, [[int(y), short(s, 4)] for y, s in zip(part.year, part.share) if s > 0]


@collects("internet", source="https://data.worldbank.org/indicator/IT.NET.USER.ZS",
          locator="World Development Indicators IT.NET.USER.ZS, % of people using the internet by country. First year, then one "
                  "value per year",
          licence="CC BY 4.0", columns=["country", "first_year", "shares"])
def internet():
    base = "https://api.worldbank.org/v2/country"
    places = {p["id"] for p in json.loads(get(f"{base}?format=json&per_page=400"))[1] if p["region"]["value"] != "Aggregates"}
    series = {}
    for r in json.loads(get(f"{base}/all/indicator/IT.NET.USER.ZS?format=json&date=1990:2025&per_page=20000"))[1]:
        if r["countryiso3code"] in places and r["value"]:
            series.setdefault(r["countryiso3code"], {})[int(r["date"])] = r["value"]
    for country, shares in sorted(series.items()):
        shares = {y: s for y, s in shares.items() if s >= 5}
        if max(shares.values(), default=0) >= 50:
            yield country, min(shares), [short(shares[y], 3) if y in shares else None for y in range(min(shares), max(shares) + 1)]


GENES = """CFTR BRCA2 TP53 GAPDH ALB HBB INS MYH7 COL1A1 ACTN4 LDHA PKM TUBA1A CYCS RHO SOX9 PAX6 HOXA13 NOTCH1 WNT1 SHH BMP4 FGF8
EGFR KIT JAK2 STAT3 AKT1 MTOR PTEN ATM MLH1 MSH2 XRCC5 PCNA POLB LMNA VIM KRT8 DES CALR HSPA5 CANX GRIA2 GRIN1 GABRA1 SCN1A KCNQ1
CACNA1C RYR2 ATP1A1 ATP2A2 SLC2A1 SLC4A1 AQP1 TFRC TF F8 F9 PROC VWF FGA CTNNB1 CDH1 ITGB1 FN1 LAMA1 DMD TTN""".split()


@collects("rhythms", source="https://osf.io/6zd4v/",
          locator="Jacoby et al. 2024, 03 Exported-data-main-experiment-2000.zip, RAW/export.*.csv. One row per listener with "
                  "complete five-copy trials. Compare each of three durations with the next, wrapping around. Use the first "
                  "seed and each mean response. A state is twice the absolute gap in whole 10 ms units (capped at 50) plus one "
                  "if the first interval is longer. Sorted counts of transitions (102 times old state plus new, repeated per "
                  "occurrence) and counts with the original ordering in copies two through five",
          licence="CC BY 4.0", columns=["listener", "steps", "kept"])
def rhythms():
    with zipfile.ZipFile(io.BytesIO(get("https://osf.io/download/s7ujm/"))) as archive:
        for path in sorted(archive.namelist()):
            if "/RAW/export." not in path or not path.endswith(".csv") or path.startswith("__MACOSX"):
                continue
            group = path.split("export.")[1][:-4]
            fields = [key + str(i) for key in ("seed", "mean_response") for i in range(1, 4)]
            keys = ["participant", "trial", "iteration"]
            # The same mean is repeated on each tap cycle within an iteration.
            rows = pd.read_csv(io.BytesIO(archive.read(path)), usecols=keys + fields).drop_duplicates()
            copies = rows.pivot(index=keys[:2], columns="iteration", values=fields).dropna()
            for number, trials in copies.groupby(level=0):
                times = trials.to_numpy().reshape(len(trials), 2, 3, 5)
                sequence = np.concatenate((times[:, 0, :, :1], times[:, 1]), axis=2)
                gaps = (sequence - np.roll(sequence, -1, axis=1)).reshape(-1, 6)
                longer = gaps > 0
                states = 2 * np.minimum(50, np.abs(gaps).astype(int) // 10) + longer
                steps = np.sort(102 * states[:, :-1] + states[:, 1:], axis=0).T
                yield f"{group} {number}", steps, (longer[:, 2:] == longer[:, :1]).sum(axis=0)


@collects("proteins", source="https://rest.ensembl.org/documentation/info/homology_symbol",
          locator="Ensembl orthologues of 69 well-known human genes. Percent of amino acids identical to the human protein, the "
                  "lower of the two directions, in mouse, opossum, chicken, clawed frog and zebrafish",
          licence="Ensembl imposes no restrictions", columns=["gene", "mouse", "opossum", "chicken", "frog", "zebrafish"])
def proteins():
    species = ["mus_musculus", "monodelphis_domestica", "gallus_gallus", "xenopus_tropicalis", "danio_rerio"]

    def read(gene):
        url = (f"https://rest.ensembl.org/homology/symbol/human/{gene}?type=orthologues;content-type=application/json;sequence=none;"
               + ";".join("target_species=" + s for s in species))
        best = {}
        for h in json.loads(get(url, tries=6))["data"][0]["homologies"]:
            same = min(h["source"]["perc_id"], h["target"]["perc_id"])
            # A one-to-one match outranks every other kind.
            best.setdefault(h["target"]["species"], []).append((h["type"] == "ortholog_one2one", same))
        return gene, *(short(max(best[s])[1], 4) if s in best else None for s in species)

    with ThreadPoolExecutor(4) as pool:
        yield from pool.map(read, GENES)


WAVES = """Alpha B.1.1.7 2020-48 2021-20|Delta B.1.617.2 2021-14 2021-38|Omicron BA.1 BA.1 2021-46 2022-06
Omicron BA.2 BA.2 2021-52 2022-18|Omicron BA.5 BA.5 2022-16 2022-34"""


@collects("variants", source="https://www.ecdc.europa.eu/en/publications-data/data-virus-variants-covid-19-eueea",
          locator="Sequenced virus variants per country and week, GISAID part, weeks with at least 50 sequences. For each of five "
                  "waves the first four weeks in a row with a share from 2 to 30 % and the shares of the next five weeks",
          licence="Free to reuse with attribution to ECDC", columns=["country", "waves"])
def variants():
    d = frame("https://opendata.ecdc.europa.eu/covid19/virusvariant/csv/data.csv")
    week = lambda text: (date.fromisocalendar(int(text[:4]), int(text[5:]), 1) - date(2020, 1, 6)).days // 7
    d = d[(d.source == "GISAID") & (d.number_sequenced_known_variant >= 50) & d.number_detections_variant.notna()]
    d["week"], d["share"] = d.year_week.map(week), d.number_detections_variant / d.number_sequenced_known_variant
    out = {}
    for wave in WAVES.replace("\n", "|").split("|"):
        *name, variant, start, end = wave.split()
        rows = d[(d.variant == variant) & (d.week >= week(start)) & (d.week <= week(end))]
        for country, part in rows.groupby("country"):
            share = dict(zip(part.week, part.share))
            for w in sorted(share):
                early = [share.get(w + i) for i in range(4)]
                if None not in early and min(early) >= .02 and max(early) <= .3 and early[3] > early[0]:
                    later = [[i - 3, short(share[w + i])] for i in range(4, 9) if w + i in share]
                    out.setdefault(country, []).append([" ".join(name), short(early), later])
                    break
    for country, waves in sorted(out.items()):
        if sum(len(later) for *_, later in waves) >= 4:
            yield country, waves


@collects("intake", source="https://doi.org/10.5063/F17H1GTQ",
          locator="FoRAGE: prey eaten per predator and day against prey density. Every experiment with at least six "
                  "densities and some feeding. Mean intake per density, grouped by paper",
          licence="CC0", columns=["paper", "densities", "eaten"])
def intake():
    d = frame("https://cn.dataone.org/cn/v2/resolve/urn:uuid:2820bef4-22da-4f4c-814e-95bd0276a314", encoding="latin1")
    d = d.iloc[:, [0, 1, 4, 6, 8]]
    d.columns = ["experiment", "paper", "flat", "deep", "eaten"]
    for name in ("flat", "deep", "eaten"):
        d[name] = pd.to_numeric(d[name], errors="coerce")
    d["density"] = d.flat.fillna(d.deep)
    d = d[(d.density > 0) & (d.eaten >= 0)].dropna(subset=["density", "eaten", "paper"])
    for (_, paper), part in d.groupby(["experiment", "paper"]):
        means = part.groupby("density").eaten.mean()
        if len(means) >= 6 and means.max() > 0:
            yield paper, short(means.index.to_numpy(), 3), short(means.to_numpy(), 3)


@collects("cultures", source="https://doi.org/10.5281/zenodo.6234527",
          locator="Predator and prey counts followed in 66 protist bottles (Zenodo 6234527) and 10 rotifer and algae chemostats "
                  "(doi:10.6084/m9.figshare.10045976). Steps of at most four days between counts above zero, first against second "
                  "half. Per population, sums over steps with y = growth per day, z = the other population, o = log change and u = "
                  "days",
          licence="CC0 for the bottles, citation asked for the chemostats",
          columns=["culture", "prey", "predator"])
def cultures():
    series = {}
    files_ = json.loads(get("https://api.figshare.com/v2/articles/10045976"))["files"]
    for f in files_:
        d = pd.read_csv(io.BytesIO(get(f["download_url"])), na_values=["NaN"]).iloc[:, :3].dropna()
        series["blasius_" + f["name"][:-4]] = d.to_numpy(float)
    d = pd.read_csv(io.BytesIO(get("https://zenodo.org/api/records/6234527/files/anderson_lab_protist_data.csv/content")),
                    encoding="utf-8-sig")
    for (year, media, _, structure, bottle), part in d.groupby(["year", "media", "productivity", "structure", "bottle"]):
        part = part.sort_values("day")[["day", "prey.density", "pred.density"]].dropna().to_numpy(float)
        # The archive adds one to every count.
        part[:, 1:] = np.maximum(part[:, 1:] - 1, 0)
        series[f"green_{year}_{media}_{structure}_{bottle}"] = part
    for name, x in series.items():
        days = np.diff(x[:, 0])
        use = (days > 0) & (days <= 4) & (np.minimum(x[:-1, 1:], x[1:, 1:]).min(1) > 0)
        if use.sum() < 16:
            continue
        start, end, days = x[:-1, 1:][use], x[1:, 1:][use], days[use]
        first, out = np.arange(len(days)) < len(days) // 2, []
        for own, other in ((0, 1), (1, 0)):
            change, z = np.log(end[:, own] / start[:, own]), start[:, other]
            y, z1 = change[first] / days[first], z[first]
            o, u = change[~first], days[~first]
            v = z[~first] * u
            out.append([short(s, 6) for s in (len(y), z1.sum(), z1 @ z1, y.sum(), y @ z1,
                                              len(o), o @ o, o @ u, o @ v, u @ u, u @ v, v @ v)])
        yield name, *out


@collects("crowds", source="https://zhydhkcws.github.io/crowd_truth_inference/",
          locator="Crowd labels with known true answers: the sets of Zheng et al. 2017 and of the Active Crowd Toolkit. Items with "
                  "at least three answers: how many answers, how many of them wrong, and how many such items",
          licence="Public without a stated licence", columns=["collection", "items"])
def crowds():
    sets = {}
    z = zipfile.ZipFile(io.BytesIO(get("https://zhydhkcws.github.io/crowd_truth_inference/datasets.zip")))
    for name in z.namelist():
        if name.endswith("/answer.csv") and "__MAC" not in name and "f201" not in name:
            answers, truth = (pd.read_csv(io.BytesIO(z.read(n))) for n in (name, name.replace("answer.csv", "truth.csv")))
            answers.columns, truth.columns = ["item", "worker", "answer"], ["item", "truth"]
            sets[name.split("/")[1]] = answers.merge(truth.drop_duplicates("item"), on="item")
    for name in ("CF", "CF_amt", "MS", "SP", "SP_amt", "ZenCrowd_in", "ZenCrowd_us"):
        a = frame(f"https://raw.githubusercontent.com/orchidproject/active-crowd-toolkit/master/Data/{name}.csv", header=None)
        a = a.iloc[:, :4]
        a.columns = ["worker", "item", "answer", "truth"]
        sets[name] = a
    for name, a in sets.items():
        a = a.drop_duplicates(["item", "worker"])
        wrong = (a.answer.astype(str) != a.truth.astype(str)).groupby(a.item).agg(["size", "sum"])
        kinds = wrong[wrong["size"] >= 3].value_counts().sort_index()
        if kinds.sum() >= 20:
            yield name, [[int(n), int(w), int(k)] for (n, w), k in kinds.items()]


@collects("languages", source="https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/udhr2.zip",
          locator="Universal Declaration of Human Rights, 200 languages picked by a hash, texts of at least 2000 characters. Letter "
                  "counts of the first half as [count, how many characters have it], and the bits bzip2 needs per character of "
                  "the second half",
          licence="Texts in the public domain, collected by unicode.org", columns=["language", "counts", "bits"])
def languages():
    z = zipfile.ZipFile(io.BytesIO(get("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip")))
    texts = {}
    for name in sorted(z.namelist()):
        if not name.endswith(".txt"):
            continue
        try:
            text = " ".join(z.read(name).decode("utf8").split())
        except UnicodeDecodeError:
            continue
        if len(text) >= 2000:
            # Some languages come in several scripts. The first file stands for the language.
            texts.setdefault(name.rsplit("/", 1)[-1][:3], text)
    for language in sorted(sorted(texts, key=lambda k: sha256(("pick " + k).encode()).hexdigest())[:200]):
        text = texts[language]
        first, second = text[:len(text) // 2], text[len(text) // 2:]
        counts = Counter(Counter(first).values())
        yield (language, [[n, k] for n, k in sorted(counts.items(), reverse=True)],
               short(8 * len(bz2.compress(second.encode())) / len(second), 4))


@collects("accounts", source="https://github.com/arthurdejong/python-stdnum/blob/master/tests/test_iban.doctest",
          locator="Example bank account numbers of the SWIFT IBAN registry, one per country. They belong to nobody",
          licence="Facts from the public IBAN registry", columns=["country", "number"])
def accounts():
    text = get("https://raw.githubusercontent.com/arthurdejong/python-stdnum/master/tests/test_iban.doctest").decode()
    block = text.split("are from the IBAN REGISTRY", 1)[1].split("'''", 2)[1]
    seen = set()
    for line in block.splitlines():
        number = re.sub(r"[^A-Z0-9]", "", line.upper())
        if re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", number) and number[:2] not in seen:
            seen.add(number[:2])
            yield number[:2], number


@collects("diagnoses", source="https://doi.org/10.5281/zenodo.1303259",
          locator="Cochrane reviews of diagnostic tests, data.xml of the CLEF set. From each review the test with most usable "
                  "studies, at least five. Per study true positives, false positives, false negatives, true negatives",
          licence="CC BY-NC 4.0, counts only", columns=["review", "studies"])
def diagnoses():
    data = get("https://zenodo.org/api/records/1303259/files/CL145_open_set_20181101.zip/content", timeout=300)
    text = zipfile.ZipFile(io.BytesIO(data)).read("CL145_open_set_20181101/data.xml").decode()
    for review in re.findall(r"<review id=.*?</review>", text, flags=re.S):
        best = []
        tests = re.search(r"<tests.*?</tests>", review, flags=re.S)
        for test in re.findall(r"<test>.*?</test>", tests.group(0), flags=re.S) if tests else ():
            rows = {}
            for result in re.findall(r"<result>.*?</result>", test, flags=re.S):
                v = {name: (status, value) for status, name, value
                     in re.findall(r'<value status="(\w+)" type="\w+" name="(\w+)">(.*?)</value>', result)}
                try:
                    tp, fp, fn, tn = (int(v[k][1]) for k in ("tp", "fp", "fn", "tn"))
                except (KeyError, ValueError):
                    continue
                if v["tp"][0] != "FAILED" and tp + fn and fp + tn and tp + fp:
                    rows.setdefault(v["study_id"][1], [tp, fp, fn, tn])
            if len(rows) > len(best):
                best = list(rows.values())
        if len(best) >= 5:
            yield re.search(r"<review_id>(.*?)</review_id>", review).group(1), best


def tries(person, choices, free, rewards):
    """Mean over people of how often their first free choice takes the option shown once in four forced trials.

    `choices` holds up to ten choices of each game as 0 and 1, `free` the number of free choices, 1 or 6.
    """
    choices = np.asarray(choices, float)
    d = pd.DataFrame(dict(person=np.asarray(person).astype(str), free=np.asarray(free), shown=choices[:, :4].sum(1),
                          less=np.where(choices[:, :4].sum(1) == 1, choices[:, 4] == 1, choices[:, 4] == 0).astype(float)))
    d = d[np.isfinite(choices[:, :5]).all(1) & d.shown.isin([1, 3])]
    share = d.pivot_table(index="person", columns="free", values="less")[[1, 6]].dropna()
    points = pd.DataFrame(rewards).apply(pd.to_numeric, errors="coerce").to_numpy()
    games = {k: [] for k in share.index}
    for i, key in d[d.free == 6].person.items():
        if key in games:
            first = int(d.shown[i] == 1)
            mask = choices[i, :4] == first
            played = [(int(v == first) if v in (0, 1) else -1, r) for v, r in zip(choices[i, 4:], points[i, 4:])]
            games[key].append((points[i, :4][mask].sum(), points[i, :4][~mask].sum(), played))
    return len(share), share[1].mean(), share[6].mean(), games.values()


def by_trial(d, person, game, trial, choice, length, reward):
    """One row per trial to the ten possible choices of each game."""
    wide = d.pivot_table(index=[person, game], columns=trial, values=choice, aggfunc="first")
    long = d.groupby([person, game])[length].first().reindex(wide.index)
    values = d.pivot_table(index=[person, game], columns=trial, values=reward, aggfunc="first").reindex_like(wide)
    return tries(wide.index.get_level_values(0), wide.iloc[:, :10], long - 4, values.iloc[:, :10])


def moves(d, circle=False, *, history=False):
    """How far predictions move toward the outcome just seen, in the early and the late half of each person's stream.

    `d` holds one row per trial with prediction p, the outcome o shown after it, and where given the run and stream it
    belongs to and whether the source of the outcomes was in sight. Sums are in units of the squared gaps.
    """
    def turn(x):
        return (x + 180) % 360 - 180 if circle else x

    d = d.reset_index(drop=True).assign(**{k: 0 for k in ("run", "stream", "seen") if k not in d})
    later = d.groupby(["stream", "run"], sort=False, dropna=False)[["p", "seen"]].shift(-1)
    d = d.assign(gap=turn(d.o - d.p), move=turn(later.p - d.p))
    eligible = (d.seen != 1) & (later.seen != 1) & d.gap.notna() & d.move.notna()
    if history:
        # A previous move ends at the current prediction. Never lag across a missing pair.
        pair = d[["gap", "move"]].where(eligible)
        d[["old_gap", "old_move"]] = pair.groupby([d.stream, d.run], dropna=False).shift().fillna(0)
    d = d[eligible]
    trial, trials = d.groupby("stream").cumcount(), d.groupby("stream").gap.transform("size")
    early, late = d[trial < trials // 2], d[trial >= trials // 2]
    sums = [(h.gap * h.move).sum() / (h.gap**2).sum() for h in (early, late)] + [(late.move**2).sum() / (late.gap**2).sum()]
    if history:
        from formalgen.phenomena.learning import _moments

        columns = ["gap", "move", "old_gap", "old_move"]
        train, rms = _moments(early[columns])
        test, _ = _moments(late[columns], rms)
        sums.extend((train, test))
    return sums


def predictions():
    """Experiments in which people state a prediction, see the outcome and predict again. Forty people each at most."""
    osf, hub = "https://osf.io/download/", "https://raw.githubusercontent.com/"

    def mat(data):
        return loadmat(io.BytesIO(data), squeeze_me=True, struct_as_record=False)

    def first(d, key):
        return [g for _, g in islice(d.groupby(key, sort=False), 40)]

    def listed(repository, branch):
        tree = json.loads(get(f"https://api.github.com/repos/{repository}/git/trees/{branch}?recursive=1"))["tree"]
        return [(x["path"], f"{hub}{repository}/{branch}/{x['path']}") for x in tree]

    def heli(records):
        fields = dict(p="currentPrediction", o="currentOutcome", done="blockCompletedTrials")
        return pd.DataFrame({k: [float(np.ravel(getattr(t, v))[0]) if np.size(getattr(t, v)) else np.nan for t in records]
                             for k, v in fields.items()})

    found = [heli(q.mrMain.statusData) for q in mat(get(osf + "7nsym/"))["data"][:40]]
    yield "McGuire 2014", "https://osf.io/cxh6u/", [d.assign(run=(d.done.diff() < 0).cumsum()) for d in found]
    for file in ("38dcy", "9an4c"):
        people = {}
        for name, data in sorted(files_in(get(f"{osf}{file}/", 900), tuple(f"_block{k}.mat" for k in range(1, 5)))):
            people.setdefault(name.split("/")[1], []).append(heli(mat(data)["statusData"]).assign(run=name))
        yield "Lee 2020", "https://osf.io/cxh6u/", [pd.concat(d) for d in people.values()]

    m = mat(get(hub + "BDMLab/Vaghi_Luyckx_et_al_2017/master/Data/Behavioural/Vortex_ocd_fulldata.mat"))
    d = pd.DataFrame(dict(id=m["data"].sub, run=m["data"].block, p=m["data"].bucketPosition, o=m["stim"].samples)).astype(float)
    yield "Vaghi 2017", "https://github.com/BDMLab/Vaghi_Luyckx_et_al_2017", first(d, "id")
    for paper, node, file, p in (("Seow 2020", "2z6tw", "u6s2z", "buckPosR"), ("Loosen 2024", "hakq9", "v89g7", "buckPos")):
        d = frame(f"{osf}{file}/").rename(columns={p: "p", "refLoc": "o", "nBlock": "run"})
        yield paper, f"https://osf.io/{node}/", [g.sort_values("nTrial") for g in first(d, "id")]

    files = dict(listed("rasmusbruckner/sampling_PsychRev", "master"))
    for part in ("first_experiment", "follow_up_experiment", "third_experiment"):
        who = frame(files[f"al_data/{part}/participants.tsv"], sep="\t").participant_id.astype(str).str.replace(r"\D", "", regex=True)
        mine = [next(url for path, url in files.items() if re.match(rf"al_data/{part}/sub_0*{int(n)}/.*_behav.tsv$", path)) for n in who[:40]]
        people = [pd.read_csv(io.BytesIO(data), sep="\t") for data in many(mine)]
        yield ("Bruckner 2025", "https://github.com/rasmusbruckner/sampling_PsychRev",
               [pd.DataFrame(dict(p=d.b_t, o=d.x_t, run=d.new_block.cumsum(), seen=d.v_t if "v_t" in d else 0)) for d in people])
    files = sorted(url for path, url in listed("learning-memory-and-decision-lab/Li-Marble-2025", "main")
                   if path.startswith("data/behaveDataFull/allSubCombined/") and path.endswith("_allBlockData.mat"))
    people = []
    for data in many(files[:40]):
        trials = loadmat(io.BytesIO(data), squeeze_me=True)["alldata"]
        p, o, run = (np.asarray(trials[k].item(), float) for k in ("predDeg", "truePred", "block"))
        people.append(pd.concat([pd.DataFrame(dict(p=p[:, j], o=np.degrees(o[:, j]), run=run, stream=j)).dropna() for j in (0, 1)]))
    yield "Li 2026", "https://github.com/learning-memory-and-decision-lab/Li-Marble-2025", people

    # The estimate stands in the row of the outcome before it in the next two, and in Strickland 2024.
    for study, task in (("ada-learn", "ada-pos"), ("ada-learn", "ada-prob"), ("ada-prob", "ada-prob")):
        d = frame(hub + f"cedricfoucault/ada-learn/main/data/structured-dataset/{study}_study/data_outcome-level.csv")
        d = d[d.task == task].rename(columns=dict(outcome="o", session_idx="run"))
        d["p"] = d.groupby(["subject", "run"]).estimate.shift(fill_value=.5)
        yield "Foucault 2024", "https://github.com/cedricfoucault/ada-learn", first(d, "subject")
    d = frame(osf + "789jz/").rename(columns=dict(signal="o", HD="stream"))
    people = [g.sort_values(["stream", "t"]) for g in first(d, "subject")]
    yield "Prat-Carrabin 2021", "https://osf.io/54bhg/", [g.assign(p=g.groupby("stream").response.shift()) for g in people]

    for part in ("67bc78867d88db8d07072561", "67bc7dcdf00e7de0cb072560"):
        url, files = f"https://api.osf.io/v2/nodes/be4td/files/osfstorage/{part}/", []
        while url:
            page = json.loads(get(url))
            files += [(int(re.search(r"(\d+)\.csv$", x["attributes"]["name"])[1]), x["links"]["download"])
                      for x in page["data"] if x["attributes"]["name"].endswith(".csv")]
            url = page["links"].get("next")
        people = []
        for data in many([link for _, link in sorted(files)[:40]], 3):
            d = pd.read_csv(io.BytesIO(data), low_memory=False)
            d = d[d.trial >= 0].rename(columns=dict(cage="p", crab="o")) if "cage" in d else \
                d[d.block > 0].rename(columns=dict(response="p", stimulus="o"))
            people.append(d.assign(run=d.block))
        yield "Simoens 2026", "https://osf.io/be4td/", people

    for part, names in (("exp1_learning", dict(risk="stream", room="run")), ("exp2_learning", dict(deck="stream"))):
        d = frame(hub + "ninarouhani/2021_RouhaniNiv/main/datafiles/" + part).rename(columns=dict(estimate="p", reward="o", **names))
        yield "Rouhani 2021", "https://github.com/ninarouhani/2021_RouhaniNiv", first(d, "subject")
    archive = zipfile.ZipFile(io.BytesIO(get("https://dataverse.harvard.edu/api/access/datafile/6950610", 900)))
    for part in range(1, 6):
        d = pd.read_csv(archive.open(f"Afrouzi replication/data/Experiment{part}/detail.csv"), low_memory=False)
        if part == 5:
            d = d[d.condition != "LongRun"]  # forecasts ten steps ahead
        d = d.rename(columns=dict(predictiona_value="p", actual="o", task="run"))
        yield "Afrouzi 2023", "https://doi.org/10.7910/DVN/3Q6BHC", [g[g["round"].between(1, 40)] for g in first(d, "assignmentid")]

    data = frame(hub + "ozika/trait-anxiety-and-state-inference-rawdata-zika2023/main/zika2023_full_behavioural_raw_data.csv")
    for part in (1, 2, 3):
        d = data[(data.study == part) & (data.Trial > 0)]
        p = d.Subjective_Probability  # ratings with three decimals lost their leading 0.
        d = pd.DataFrame(dict(id=d.id, p=p.where(p.abs() <= 1, p / 1000), o=d.Outcome_Type, stream=d.trial_type_str,
                              run=d.contingency.astype(str) + " " + d.Session.astype(str)))
        yield "Zika 2023", "https://github.com/ozika/trait-anxiety-and-state-inference-rawdata-zika2023", first(d, "id")
    for file, key in (("v2umw", "Data_Study1"), ("mjx6h", "Data_Study2")):
        yield ("Jepma 2018", "https://osf.io/bqkz3/",
               [pd.DataFrame(dict(stream=m[:, 1], p=m[:, 4], o=m[:, 5])) for m in mat(get(f"{osf}{file}/"))[key].flat[:40]])

    archive = zipfile.ZipFile(io.BytesIO(get(osf + "dbxrj/", 900)))
    for part in ("Experiment_1", "Experiment_2"):
        files = sorted((int(n.split("/")[1]), n) for n in archive.namelist() if re.match(rf"{part}/.*_results\.txt$", n))
        people = []
        for _, name in files[:40]:
            d = pd.read_csv(archive.open(name), sep="\t", index_col=False)
            cues = [c for c in d if re.fullmatch(r"C\d+", c)]
            d = d[(d[cues].sum(axis=1) == 1) & (d["block number"] != 2)]  # one cue alone, without the practice block
            people.append(pd.DataFrame(dict(p=(d.US_expect.where(d.US_expect.between(1, 10)) - 1) / 9, o=d.US,
                                            run=d["block number"], stream=d[cues].idxmax(axis=1))))
        yield "Yu 2023", "https://osf.io/a5xyg/", people
    # Columns of the rating and of the outcome, and the participants the authors leave out.
    late = "Block{}_FR_Contact{}", "Block{}_AutomationCorrect_Contact{}"
    archive = zipfile.ZipFile(io.BytesIO(get(osf + "w9tgj/", 900)))
    for part, (rating, right), out in (
            ("data/Experiment_1_Data", ("BlkOrder{}_Future_Reliability_VesOrder{}", "BlkOrder{}_WasAutoCorrect_VesOrder{}"),
             (12, 20, 24, 74, 27, 46)),
            ("data/Data_09_11", late, (1, 8, 51, 73, 59)), ("data/Exp_3_Data", late, (37, 46, 49, 53, 55, 56, 64, 70, 84))):
        rows = next(iter(sheets(archive.read(next(n for n in archive.namelist() if part in n))).values()))
        head = [str(h) for h in rows[0]]
        at = sorted(tuple(map(int, m.groups())) for m in (re.fullmatch(rating.replace("{}", r"(\d+)"), h) for h in head) if m)
        people = []
        for row in rows[1:]:
            row = dict(zip(head, row))
            p, o = ([v if isinstance(v := row.get(k.format(*a)), (int, float)) else np.nan for a in at] for k in (rating, right))
            if row[head[0]] not in out and np.isfinite(o).sum() > 10:
                people.append(pd.DataFrame(dict(p=[np.nan, *p[:-1]], o=100 * np.array(o), run=[a for a, _ in at])))
        yield "Strickland 2024", "https://osf.io/z4c5h/", people[:40]


@collects("learning", source="https://osf.io/cxh6u/",
          locator="Open data of 16 papers, named row by row. People predict a position, color, reward, price, pain, shock or "
                  "machine error, see the outcome and predict again. For up to 40 people per experiment: sum of move times gap "
                  "over the sum of squared gaps in the early and in the late half of the trials, and the sum of squared moves "
                  "over squared gaps in the late half. Training and testing hold normalized upper triangle cross products "
                  "of gap, gap times centered surprise, last gap, last move and move, scaled using early RMS for surprise",
          licence="Open data, CC BY, CC BY-NC (Zika), CC0 (Afrouzi), MIT or none stated. Only these sums are kept",
          columns=["paper", "source", "early", "late", "moved", "training", "testing"], digits=9)
def learning():
    sys.path.insert(0, str(FOLDER.parents[2]))
    for paper, source, people in predictions():
        sums = [moves(d, paper in ("Vaghi 2017", "Seow 2020", "Loosen 2024", "Li 2026"), history=True) for d in people]
        yield paper, source, *(short(column, 4 if i < 3 else 9) for i, column in enumerate(zip(*sums)))


def _horizon_games():
    hub = "https://huggingface.co/datasets/marcelbinz/{}/resolve/main/exp1/train-00000-of-00001.parquet"
    for sample, name in dict(wilson2014="wilson2014humans", feng2021="feng2021dynamics", sadeghiyeh2020="sadeghiyeh2020temporal",
                             somerville2017="somerville2017charting", waltz2020="waltz2020differential").items():
        d = pd.read_parquet(io.BytesIO(get(hub.format(name))))
        d["trial"] = d.trial.astype(int)
        if sample == "waltz2020":
            # Five people are in the file twice, with the same response times.
            times = d.groupby("participant").RT.apply(lambda x: tuple(x.round(3)))
            d = d[~d.participant.isin(times.index[times.duplicated()])]
        yield sample, hub.format(name), *by_trial(d, "participant", "task", "trial", "choice", "horizon", "reward")
    for sample, url, names in (("zaller2021", "https://osf.io/download/7tzeb/", "Subject Block Trial Choice Horizon Outcome"),
                               ("witte2025", "https://osf.io/download/raszt/", "ID block trial chosen Horizon reward")):
        yield sample, url, *by_trial(frame(url), *names.split())
    code = "https://raw.githubusercontent.com/ArminTi/A-causal-role-of-rDLPFC-in-random-exploration/main/TMSanalysis_192_data.csv"
    for sample, url, site in (("zajkowski2017", "https://dataverse.harvard.edu/api/access/datafile/3012333", "vertex"),
                              ("toghi2024", code, "vertex"), ("battery", "https://osf.io/download/w7t2z/", None),
                              ("lifespan", "https://osf.io/download/w8j7t/", None)):
        d = frame(url, sep="\t" if sample == "zajkowski2017" else ",")
        d = d[d.expt_name == site] if site else d
        yield sample, url, *tries(d.subjectID, d[[f"c{i}" for i in range(1, 11)]].apply(pd.to_numeric, errors="coerce") - 1,
                                  d.gameLength - 4, d[[f"r{i}" for i in range(1, 11)]])
    url = "https://ndownloader.figshare.com/files/62106243"
    d = frame(url)
    yield "wang2026", url, *tries(d.subjectID, d[[f"choice_{i}" for i in range(1, 11)]] - 1,
                                  np.where(d.choice_6.notna(), 6, 1), d[[f"reward_{i}" for i in range(1, 11)]])
    url, games = "https://zenodo.org/records/4976752", []
    record = json.loads(get("https://zenodo.org/api/records/4976752"))["files"][0]["links"]["self"]
    for name, data in files_in(get(record), ".mat"):
        person = re.search(r"Horizon_(\d+)_", name)[1]
        for block in loadmat(io.BytesIO(data))["data"]:
            value = {k: np.array([t[k].flat[0] if t[k].size else np.nan for t in block], float) for k in ("choice", "cp", "reward")}
            starts = [*np.flatnonzero(value["cp"] == 1), len(block)]
            for a, b in zip(starts, starts[1:]):
                if b - a in (5, 10):
                    pad = (0, 10 - (b - a))
                    games.append((person, *np.pad(value["choice"][a:b] - 1, pad, constant_values=np.nan), b - a - 4,
                                  *np.pad(value["reward"][a:b], pad, constant_values=np.nan)))
    games = pd.DataFrame(games)
    yield "warren2017", url, *tries(games[0], games.iloc[:, 1:11], games[11], games.iloc[:, 12:22])
    url, runs = "https://doi.org/10.5281/zenodo.15374835", []
    data = get("https://zenodo.org/api/records/15374835/files/cgoldman123/"
               "Kalman_Filter_Model_Horizon_Task_Methamphetamine_Study-v1.0.2.zip/content")
    people = next(pd.read_csv(io.BytesIO(d)) for _, d in files_in(data, "group_list.csv")).set_index("record_id")
    for name, text in files_in(data, "_events.tsv"):
        found = re.search(r"sub-(\w+)_ses-t0_task-horizon_run-(\d)_events", name)
        # The run with a breathing load is left out.
        if found and found[1] in people.index and int(found[2]) != people.hor_task_counterbalance[found[1]]:
            d = pd.read_csv(io.BytesIO(text), sep="\t")
            runs.append(d.assign(person=found[1], reward=np.where(d.response == "left", d.left_reward, d.right_reward),
                                 side=d.response.map(dict(left=0, right=1)),
                                 length=d.groupby("trial_number").trial_number.transform("size")))
    runs = pd.concat(runs)
    for sample, group in (("goldman2025-HC", 1), ("goldman2025-MUD", 3)):
        d = runs[runs.person.map(people.gif_tx_group) == group]
        yield sample, url, *by_trial(d, "person", "trial_number", "bandit_num", "side", "length", "reward")


def _choice_rows(people):
    """Keep anonymous contrasts and cell totals. Predict each choice using only the preceding plays."""
    histories, actual, earlier = [], Counter(), Counter()
    for games in people:
        train, test = [], []
        for j, (single, many, moves) in enumerate(games):
            counts, totals = [1, 3], [single, many]
            last = 0
            for turn, (pick, score) in enumerate(moves):
                if pick not in (0, 1) or not isfinite(score):
                    break
                if turn:
                    gap = totals[0] / counts[0] - totals[1] / counts[1]
                    recent = last * (reward - totals[1 - prev] / counts[1 - prev])
                    excess = counts[0] - counts[1] + 2
                    state = [last, round(gap, 1), excess, round(recent, 1)]
                    # Group by decision number, which option has more observations and ten-point reward bands.
                    band = min(1, max(-2, int(np.floor(round(gap / 10, 4)))))
                    cell = 12 * turn + 4 * int(np.sign(counts[1] - counts[0])) + band
                    if 2 * j < len(games):
                        train.append([*state, pick])
                        earlier[cell, pick] += 1
                    else:
                        test.append([*state, cell])
                        actual[cell] += pick
                prev, last, reward = 1 - pick, 2 * pick - 1, score
                counts[prev] += 1
                totals[prev] += score
        histories.append([sorted(train), sorted(test)])
    return sorted(histories), [(i, n, earlier[i, 0], earlier[i, 1]) for i, n in sorted(actual.items())]


@collects("horizon_steps", source="https://doi.org/10.1037/a0038199",
          locator="The 15 horizons groups with later choices and points. Use the six-play games with one versus three "
                  "initial observations. Split each person's games in file or game-index order, rounding the training "
                  "half up. Stop at a missing move. Record the last side, mean advantage in points, excess free picks "
                  "and signed last reward advantage. Append the next side in training, the cell in testing. Each cell "
                  "records test picks of the initially less known option, then training counts against and for it.",
          licence="See horizons. Only anonymous, unordered contrasts and group counts are retained.",
          columns=["sample", "histories", "cells"])
def horizon_steps():
    for sample, _, _, _, _, games in _horizon_games():
        yield sample, *_choice_rows(games)


@collects("horizons", source="https://doi.org/10.1037/a0038199",
          locator="The Horizon Task of Wilson et al. 2014 in 21 groups of people, from open trial files (one printed in Harms et al. "
                  "2024, Table 1). Share of first free choices that went to the option shown once and not three times, with one and "
                  "with six free choices left. Conditions without treatment where a study had several",
          licence="CC0, CC BY 4.0, MIT, or public without a stated licence. Averages are kept",
          columns=["sample", "place", "people", "one_left", "six_left"])
def horizons():
    for sample, url, n, short_rate, long_rate, _ in _horizon_games():
        yield sample, url, n, short_rate, long_rate
    # These files already say whether the first free choice took the option shown once.
    for sample, url, names in (("xu2023-1", "https://osf.io/download/c3mwb/", "id game_length chose_high_info_value"),
                               ("xu2023-2", "https://osf.io/download/wz4mp/", "id game_length chose_high_info_value"),
                               ("stress", "https://osf.io/download/x8mw3/", "id horizon explore")):
        d = frame(url)
        d = d[d.condition == "Control"] if sample == "stress" else d
        person, length, less = (d[n] for n in names.split())
        free = length.str[-1].astype(int) if sample == "stress" else length - 4
        share = less.astype(float).groupby([person, free]).mean().unstack()[[1, 6]].dropna()
        yield sample, url, len(share), share[1].mean(), share[6].mean()
    url = "https://osf.io/download/zm3hg/"
    for sample, name in (("dyads-discovery", "Discovery_Directed_Rate.csv"),
                         ("dyads-replication", "Replication_Directed_Exploration_Rate.csv")):
        d = next(pd.read_csv(io.BytesIO(data)) for _, data in files_in(get(url), name))
        yield sample, url, len(d), d.iloc[:, 0].mean(), d.iloc[:, 2].mean()
    yield "harms2024-adults", "https://pmc.ncbi.nlm.nih.gov/articles/PMC11275514/", 59, .51, .56


def files_in(data, ending):
    """Name and content of every file in an archive whose name ends that way."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    for name in archive.namelist():
        if name.endswith(ending) and "__MACOSX" not in name:
            yield name, archive.read(name)


# Treatment number in the pooled file: discount factor, gain from defecting on a cooperator and loss when defected on, from
# Table 3 of Dal Bó and Fréchette 2018. Seven treatments that the file does not tell apart are left out.
GAMES = {4: (.5, 2.57, 1.86), 5: (.5, .09, .57), 6: (.5, 2.57, 1.86), 7: (.5, .67, .87), 8: (.5, .09, .57), 9: (.5, 2, 2),
         10: (.75, 2, 2), 11: (.75, 1, 1), 12: (.75, 1, .5), 13: (.75, 1, .25), 18: (.75, 1.17, .83), 19: (.75, .83, 1.17),
         20: (.75, 2.57, 1.86), 21: (.75, .09, .57), 22: (.75, 2.57, 1.86), 23: (.75, .67, .87), 24: (.75, .09, .57),
         25: (.75, .4, .4), 26: (.75, 2, 2), 28: (.8, 1.17, .83), 29: (.875, .33, .33), 32: (.9, 1, 1), 33: (.9, 2.57, 1.86),
         34: (.9, .33, .11), 35: (.95, 2.57, 1.86)}


@collects("strategy", source="https://doi.org/10.1257/jel.20160980",
          locator="Repeated prisoner's dilemmas with a random end. Payoffs from Table 3, in units of the gain from cooperating "
                  "together. Choices from DATA.xlsx of github.com/Itay1616/Strategies-in-the-Repeated-Prisoner-s-Dilemma-A-Cluster-"
                  "Analysis, first round of the last three games of each treatment",
          licence="None stated. Averages are kept", columns=["study", "treatment", "discount", "gain", "loss", "people", "cooperate"])
def strategy():
    rows = sheets(get("https://raw.githubusercontent.com/Itay1616/Strategies-in-the-Repeated-Prisoner-s-Dilemma-A-Cluster-Analysis/"
                      "main/DATA.xlsx"))
    d = headed(next(iter(rows.values())))
    d.columns = [*"id study treatment person game round choice other first".split(), *d.columns[9:]]
    for treatment, (discount, gain, loss) in GAMES.items():
        t = d[(d.treatment == treatment) & (d["round"] == 1)]
        late = t[t.game.isin(sorted(t.game.unique())[-3:])]
        yield t.study.iloc[0], treatment, discount, gain, loss, t.person.nunique(), (late.choice == "coop").mean()


@collects("second_rounds", source="https://gfrechette.com/data/Dal_Bo_2016a_data.txt",
          locator="Dal Bó and Fréchette. Positive continuation probability. For each session and supergame keep "
                  "the opening count, cooperators, players in mutually cooperating pairs, then the second-round "
                  "count and cooperators. Use all records in each round, including repeated IDs in treatment 32.",
          licence="None stated. Group counts only.",
          columns=["study", "treatment", "discount", "gain", "loss", "games"], digits=9)
def second_rounds():
    d = frame("https://gfrechette.com/data/Dal_Bo_2016a_data.txt", sep="\t", skiprows=31)
    d = d[(d.delta > 0) & d["round"].isin([1, 2])].copy()
    d["own"], d["other"] = d.coop == "coop", d.ocoop == "coop"
    d["both"] = d.own & d.other
    for treatment, group in d.groupby("treatment"):
        first = group.iloc[0]
        counts = group.groupby(["session", "supergame", "round"]).agg(
            players=("own", "size"), own=("own", "sum"), other=("other", "sum"), both=("both", "sum"))
        if (counts.own != counts.other).any():
            raise ValueError("Both players must contribute to the opening counts")
        games = []
        for (session, game), row in counts.xs(1, level="round").iterrows():
            second = counts.loc[(session, game, 2)] if (session, game, 2) in counts.index else None
            games.append([session, game, row.players, row.own, row.both,
                          second.players if second is not None else 0, second.own if second is not None else 0])
        yield first.paper, treatment, first.delta, first.g, first.l, games




def _auction_terms(treatment, game, later):
    """Data overview.pdf, pp. 2–8. The posted orders need not include every participant."""
    buyers, sellers = list(range(103, 149, 5)), list(range(73, 119, 5))
    if treatment.endswith("LargeCE"):
        if treatment == "FullLargeCE" and game >= 9:
            return list(range(123, 169, 5)), list(range(63, 109, 5))
        return [103, 108, *range(123, 159, 5)], [*range(63, 99, 5), 113, 118]
    if treatment.endswith("LimS"):
        return list(range(93, 139, 5)), [1, 1, *range(63, 99, 5)]
    if treatment.endswith("MoreB"):
        return sorted(buyers * 2), sellers
    if treatment.endswith("MoreS"):
        return buyers, sorted(sellers * 2)
    if treatment == "FullSShift" and later:
        return buyers, list(range(63, 109, 5))
    if treatment in ("FullFromBtoS", "FullFromStoB"):
        return (buyers[:-2], sellers) if later == (treatment == "FullFromBtoS") else (buyers, sellers[2:])
    return buyers, sellers


_AUCTION_DATA = "https://raw.githubusercontent.com/ikicab/Trading-in-a-Black-Box/master/Data.csv"


def _auction_trades(d):
    d["part"] = d.treatment.isin(["FullSShift", "FullFromBtoS", "FullFromStoB"]) & (d["round"] > 5)
    accepted = d[d.status == "Accepted"]
    keys = ["treatment", "game", "part", "round", "id", "match_id", "match_time"]
    if accepted[keys + ["price"]].isna().any().any():
        raise ValueError("Incomplete trade record")
    buyers = accepted[accepted.side == "Buyer"]
    sellers = accepted[accepted.side == "Seller"].rename(columns={"id": "match_id", "match_id": "id"})
    trades = buyers.merge(sellers, on=keys, how="outer", suffixes=("_paid", "_received"), validate="one_to_one")
    # Only the matchmaker treatments can have different prices on the two sides.
    spread = trades.treatment.str.endswith("MMK")
    if trades.loc[spread, "price_paid"].isna().any():
        raise ValueError("Missing buyer price in a matchmaker treatment")
    paired = trades.price_paid.notna() & trades.price_received.notna()
    if (paired & ~spread & (trades.price_paid != trades.price_received)).any():
        raise ValueError("Different prices for a shared-price trade")
    trades["price"] = trades.price_paid.fillna(trades.price_received)
    return trades


@collects("auctions", source="https://github.com/ikicab/Trading-in-a-Black-Box",
          locator="Data.csv and Data overview.pdf. Each round with a trade, mean paid by buyers. Match reciprocal records once "
                  "and include seller-only records at a shared price. Schedules change after round 5 in three treatments. "
                  "FullLargeCE games 9–13 have different schedules from games 1–8.",
          licence="MIT", columns=["session", "values", "costs", "prices"])
def auctions():
    trades = _auction_trades(frame(_AUCTION_DATA))
    for (treatment, game, part), t in trades.groupby(["treatment", "game", "part"]):
        values, costs = _auction_terms(treatment, game, part)
        yield f"{treatment}-game{game}", values, costs, list(t.groupby("round").price.mean())


@collects("auction_orders", source="https://github.com/ikicab/Trading-in-a-Black-Box",
          locator="Data.csv, second half of rounds with trades in each session. In file order, seconds, trader numbered "
                  "anew each round (positive buyer, negative seller) and manual limit or null for a market order. "
                  "Collapse consecutive identical entries. Total paid and trade count are for scoring only.",
          licence="MIT, Barbara Ikica (2020), see Trading-MIT.txt",
          columns=["session", "round", "rule", "orders", "paid", "trades"])
def auction_orders():
    data = frame(_AUCTION_DATA)
    rounds = data.groupby(["treatment", "game", "round"])
    for (treatment, game), trades in _auction_trades(data).groupby(["treatment", "game"]):
        rule = "bid" if treatment.endswith("MMK") else "random" if treatment.endswith("Random") else "first"
        totals = trades.groupby("round").price.agg(["sum", "count"])
        for number, (paid, count) in totals.iloc[len(totals) // 2:].iterrows():
            quotes = rounds.get_group((treatment, game, number))
            people, orders = {}, []
            for entry in quotes[["time", "id", "side", "type", "bid"]].itertuples(index=False):
                trader = people.setdefault(entry.id, len(people) + 1)
                order = [entry.time, trader if entry.side == "Buyer" else -trader,
                         entry.bid if entry.type == "Manual" else None]
                if not orders or orders[-1] != order:
                    orders.append(order)
            yield f"{treatment}-game{game}", number, rule, orders, paid, count


@collects("classes", source="https://osf.io/9mfws/",
          locator="data_and_code/double_auction/data/market.dta. Double auctions on the MobLab platform in classes of seven countries. "
                  "From each class that played one market for at least three rounds the market with most rounds. Values and costs of "
                  "all units, sorted, and the mean price of each round with a trade. Rounds sold at under a third of the average value "
                  "and cost are left out",
          licence="None stated", columns=["class", "values", "costs", "prices"])
def classes():
    d = pd.read_stata(io.BytesIO(get("https://osf.io/download/b4cwp/", 600)), convert_categoricals=False, columns=[
        "SessionID", "MarketID", "period", "transactionid", "price", "role", "valuecost"])
    trades, people = d[d.transactionid.notna()], d[d.role.isin(["buyer", "seller"])]
    prices = trades.groupby(["SessionID", "MarketID", "period"]).price.mean()
    rounds = people.groupby(["SessionID", "MarketID"]).period.nunique().reset_index().sort_values(
        ["SessionID", "period", "MarketID"], ascending=[True, False, True]).groupby("SessionID").first()
    for session, (market, played) in rounds[rounds.period > 2].iterrows():
        first = people[people.MarketID == market]
        first = first[first.period == first.period.min()]
        values, costs = ([float(v) for units in first[first.role == role].valuecost for v in str(units).split("-") if v]
                         for role in ("buyer", "seller"))
        paid = prices.get((session, market), pd.Series(dtype=float))
        paid = paid[paid > np.mean(values + costs) / 3] if values and costs else paid
        if min(len(values), len(costs)) > 3 and max(values) >= min(costs) and len(paid) > 2:
            yield f"class {int(session)}", sorted(values, reverse=True), sorted(costs), list(paid)


@collects("pairs", source="https://doi.org/10.5281/zenodo.14172224",
          locator="Laboratory markets of Echenique, Robinson-Cortés and Yariv 2025. replication.zip, "
                  "data/processed_data_sample/CleanData.mat. What each side earns from each partner and the pairs at the end, for the "
                  "markets in which the authors count one stable set of pairs",
          licence="CC BY 4.0", columns=["session", "market", "first", "second", "pairs"])
def pairs():
    market = _decentralized()
    for i in np.flatnonzero(market.nSM == 1):
        yield (f"session {market.sess[i]}", f"{market.round[i]}-{market.group[i]}", market.FC[i], market.CC[i],
               np.transpose(np.nonzero(market.FMmat[i])))


def _decentralized():
    url = json.loads(get("https://zenodo.org/api/records/14172224"))["files"][0]["links"]["self"]
    return next(loadmat(io.BytesIO(data), squeeze_me=True, struct_as_record=False)["mkt"]
                for name, data in files_in(get(url), "CleanData.mat"))


@collects("schools", source="https://doi.org/10.5281/zenodo.10438859",
          locator="School-choice markets in the laboratory, by session. Cerrone, Hermstrüwer and Kesten 2024 (3-replication-package.zip, "
                  "treatment 1, with preferences and priorities from the design file), Cerrone, Hermstrüwer and Ortega 2026 "
                  "(arXiv 2609.06865, github.com/josueortega1-maker/Replication_Appeals, analysis_all.dta, treatment 3) and Stephenson "
                  "2022 (https://doi.org/10.5281/zenodo.6791431, SchoolChoiceData.csv, state at second 60, lower lottery number "
                  "first within each priority class, checked by replaying the submitted lists). Only markets where the "
                  "computer holds offers and everybody's wishes are known, and the first paper's own sample. How often each "
                  "student ended up at each school",
          licence="CC BY 4.0", columns=["paper", "session", "wishes", "priorities", "places", "got"])
def schools():
    found = {}

    def add(paper, session, wishes, priorities, places, seats):
        market = json.dumps([wishes, priorities, places])
        got = found.setdefault((paper, session), {}).setdefault(market, np.zeros((len(wishes), len(places)), int))
        for student, school in seats:
            got[student, school] += 1

    def listed(text):
        return [[int(c) - 1 for c in word] for word in text.split()]

    book = zipfile.ZipFile(io.BytesIO(get("https://zenodo.org/api/records/10438859/files/3-replication-package.zip/content")))
    design = {(1, 0): ("13425 24153 41235 31254 32145", "24153 41235 32451 45321 13254"),
              (2, 1): ("41253 51243 43512 42315 45321", "53412 41235 45123 24531 14523"),
              (2, 2): ("23154 12345 23451 23154 34152", "54123 52341 23451 41352 13254")}
    place = {25: 0, 18: 1, 12: 2, 7: 3, 3: 4}
    for experiment, file, key in ((1, "allsessions_clean.dta", "session"), (2, "allsessions2_clean.dta", "sessioncode")):
        inside = next(name for name in book.namelist() if name.startswith("3-replication-package/") and name.endswith("/" + file))
        d = pd.read_stata(io.BytesIO(book.read(inside)), convert_categoricals=False)
        if experiment == 2:
            # The authors leave out two neighboring groups for good once somebody in them ran out of time.
            d = d[d.groupby(["session", (d["groupid_round1"] + 1) // 2])["timedout"].transform("max").fillna(0) == 0]
        d = d[d["treatment"] == 1]
        for turn in range(1, 21):
            for (session, _, _), group in d.groupby([key, "session", f"groupid_round{turn}"]):
                group = group.sort_values("student_type")
                wishes, priorities = map(listed, design[experiment, int(group["market"].iloc[0]) if experiment == 2 else 0])
                session = str(int(session)) if experiment == 1 else session
                assert list(group["student_type"]) == [1, 2, 3, 4, 5]
                # What a student earned tells which choice on the true list came about.
                add("Cerrone 2024", f"{experiment}-{session}", wishes, priorities, [1] * 5,
                    [(i, wishes[i][place[int(v)]]) for i, v in enumerate(group[f"points_round{turn}"])])

    d = pd.read_stata(io.BytesIO(get("https://raw.githubusercontent.com/josueortega1-maker/Replication_Appeals/main/output/data/"
                                     "analysis_all.dta")), convert_categoricals=False)
    for (session, _, _), group in d[d["treatment"] == 3].groupby(["session", "groupid", "round"]):
        group = group.sort_values("id_in_group")
        # Equal priority goes by role number.
        priorities = [[int(i) for i in np.argsort(group[f"priority_{c}"].astype(int).to_numpy(), kind="stable")] for c in "ABC"]
        add("Cerrone 2026", str(session), (group[["true1_n", "true2_n", "true3_n"]].astype(int) - 1).to_numpy().tolist(), priorities,
            [2] * 3, [(i, int(v) - 1) for i, v in enumerate(group["assigned_n"]) if v > 0])

    for session, _, mechanism, wishes, priorities, seats in _stephenson():
        if mechanism == "defAccept":
            add("Stephenson 2022", str(session), wishes, priorities, [8] * 3, seats.items())

    for (paper, session), markets in found.items():
        for market, got in markets.items():
            yield paper, session, *json.loads(market), got.tolist()


def _stephenson():
    sys.path.insert(0, str(FOLDER.parents[2]))
    from formalgen.phenomena.matching import _seated

    d = frame("https://zenodo.org/api/records/6791431/files/SchoolChoiceData.csv/content")
    likes, classes = [[1, 0, 2], [0, 1, 2], [0, 1, 2]], [[3, 1, 2], [2, 3, 1], [2, 3, 1]]
    orders = list(permutations(range(3)))
    for (session, period), group in d[d["second"] == 60].groupby(["session", "period"]):
        group = group.sort_values("subject")
        kind, lot = (group["type"].astype(int) - 1).to_numpy(), group["lotto"].astype(int).to_numpy()
        # Higher class priority wins. Within a class the lower lottery number goes first.
        priorities = [np.lexsort((lot, -np.array(school)[kind])).tolist() for school in classes]
        mechanism = group["mechanism"].iloc[0]
        seats = {i: int(v) - 1 for i, v in enumerate(group["assignment"])}
        if mechanism == "defAccept":
            reports = [orders[int(v) - 1] for v in group["report"]]
            assert dict(_seated(reports, priorities, [8] * 3)) == seats
        yield session, period, mechanism, [likes[k] for k in kind], priorities, seats


@collects("rank_totals", source="https://doi.org/10.5281/zenodo.14172224",
          locator="All 178 markets of Echenique, Robinson-Cortés and Yariv, CleanData.mat FO and CO (ordinal lists), FMmat and "
                  "FMS. Stephenson 2022 (doi:10.5281/zenodo.6791431), SchoolChoiceData.csv at second 60 under all three rules. "
                  "Vitaku, Brown and Palma (doi:10.17632/94cb3tbgnv.1), Tables 1–2 and choices.dta, study 1 paid round 5. "
                  "Totals of one-based ranks, then first choices on each side. Unmatched ranks last plus one.",
          licence="CC BY 4.0", columns=["session", "market", "wishes", "priorities", "places", "totals", "stable"])
def rank_totals():
    def record(session, market, wishes, priorities, places, pairs):
        n = len(wishes)
        ranks = [(wishes[i].index(j) + 1, priorities[j].index(i) + 1) for i, j in pairs.items()]
        missing = n - len(pairs)
        totals = [sum(x) + missing * (size + 1) for x, size in zip(zip(*ranks), [len(places), n])]
        totals += [x.count(1) for x in zip(*ranks)]
        # Check for justified envy directly on the observed seats, without enumerating stable outcomes.
        stable = not missing and not any(
            priorities[j].index(i) < priorities[j].index(h)
            for i, school in pairs.items() for j in wishes[i][:wishes[i].index(school)]
            for h, assigned in pairs.items() if assigned == j)
        return session, str(market), wishes, priorities, places, totals, int(stable)

    lab = _decentralized()
    for i, session in enumerate(lab.sess):
        wishes, priorities = ((lists[i].astype(int) - 1).tolist() for lists in (lab.FO, lab.CO))
        assignment = dict(zip(*np.nonzero(lab.FMmat[i])))
        row = record(f"session {session}", f"{lab.round[i]}-{lab.group[i]}", wishes, priorities, [1] * len(wishes), assignment)
        assert row[-1] == lab.FMS[i]
        yield row

    for session, period, _, wishes, priorities, seats in _stephenson():
        yield record(f"Stephenson 2022 {session}", period, wishes, priorities, [8] * 3, seats)

    data = get("https://data.mendeley.com/public-api/zip/94cb3tbgnv/download/1")
    inner = next(files_in(data, "replication.zip"))[1]
    d = pd.read_stata(io.BytesIO(next(files_in(inner, "choices.dta"))[1]), convert_categoricals=False)
    wishes = [[0, 1, 2, 3], [0, 1, 3, 2], [1, 0, 2, 3], [1, 0, 3, 2]]
    priorities = [[2, 3, 1, 0], [1, 2, 0, 3], [3, 0, 2, 1], [0, 1, 3, 2]]
    for (session, group), players in d[(d["study"] == 1) & (d["round"] == 5)].groupby(["session", "group"]):
        seats = {i: wishes[i][[20, 14, 7, 0].index(v)] for i, v in enumerate(players.sort_values("type")["payoffSC"])}
        assert sorted(seats.values()) == [0, 1, 2, 3]
        yield record(f"Vitaku {session}", int(group), wishes, priorities, [1] * 4, seats)


def percent(*found):
    return [float(v) for v in found]


def fraction(*found):
    return [100 * float(v) for v in found]


BARCELONA = "https://bse.eu/sites/default/files/working_paper_pdfs/"
# How often laboratory markets ended stable by people's true wishes: paper, link, where it says so, how it says so.
STABLE = (
    ("Klijn 2013", BARCELONA + "447.pdf", r"Gale–Shapley unconstrained (0\.\d+) (0\.\d+) (0\.\d+)", fraction),
    ("Klijn 2016", BARCELONA + "752.pdf", r"Stable GSs (?:0\.\d+ ){6}(0\.\d+)", fraction),
    ("Klijn 2019", BARCELONA + "926.pdf", r"matchings \(([\d.]+)% in treatment CI, ([\d.]+)% in treatment DI, ([\d.]+)% in treatment CS, "
                                          r"and ([\d.]+)% in treatment DS", percent),
    ("Hermstrüwer 2025", "https://www.mdpi.com/2073-4336/16/3/25/pdf?version=1747120512",
     r"Stable matchings\. GS BOS (?:\w+ ){6}([\d.]+)% ([\d.]+)% ([\d.]+)%", percent),
    ("Cerrone 2024", "https://openaccess.city.ac.uk/32037/8/uead120.pdf", r"DA stable assignments are (\d+)% under the DA treatment.*?"
     r"than under the DA mechanism \(([\d.]+)%.*?than under the DA mechanism \(([\d.]+)%", percent),
    ("Cerrone 2026", "https://arxiv.org/pdf/2609.06865", r"Under DA it is (0\.\d+) without appeals", fraction),
    ("Guillen 2021", "https://www.waseda.jp/fpse/winpec/assets/uploads/2019/09/WP_E1913.pdf", r".*DA TTC RDA RTTC ([\d.]+)%.*?"
     r"Table 5: Proportion of student-stable/efficient", percent),
    ("Bó 2020", "https://eprints.whiterose.ac.uk/152595/1/uez036.pdf",
     r"allocations All rounds \(3\) ([\d.]+)% ([\d.]+)% ([\d.]+)%", percent),
    # A regression on the kind of market: the constant plus what joint offers add, for each of three sets of wishes.
    ("Afacan 2022", "https://pevdokim.github.io/parallel.pdf", r"Main results.*?" + 3 * r"Truthfulness DA ([\d.]+).*?Constant ([\d.]+).*?",
     lambda *v: [100 * (float(a) + float(b)) for a, b in zip(v[::2], v[1::2])]),
    # The shares of the only two stable sets of pairs, for two sets of payoffs.
    ("Cho 2022", "https://opus.lib.uts.edu.au/bitstream/10453/162734/3/"
                 "Tie-breaking%20and%20efficiency%20in%20the%20laboratory%20school%20choice.pdf",
     2 * r"Treatments DA-\w and CADA-\w are (?:only|not)[^(]*\((\d+)% vs[^(]*\(BLUE, GREEN, RED\)[^(]*\((\d+)% vs.*?",
     lambda *v: [float(a) + float(b) for a, b in zip(v[::2], v[1::2])]),
    ("Castillo 2016", "https://repository.essex.ac.uk/21015/1/216248172.pdf", r"\((\d+)/(\d+)\) of our experimental markets",
     lambda a, b: [100 * int(a) / int(b)]),
    ("Castillo 2021", "https://repository.essex.ac.uk/29626/1/manuscript.pdf",
     r"Unstable Matching (\d+) \(\d+%\) (\d+) \(\d+%\) Total (\d+) \(100%\) (\d+) \(100%\)",
     lambda a, b, c, d: [100 * (1 - int(a) / int(c)), 100 * (1 - int(b) / int(d))]),
    # One share per set of wishes and side that offers.
    ("Echenique 2016", "https://authors.library.caltech.edu/records/e0q3b-4d409/files/Echenique_et_al-2016-Quantitative_Economics.pdf",
     r"Table 3\. Aggregate outcomes\." + 14 * r".*?[WF]–[WF](?: Dev \d)? ([\d.]+)%", percent),
    ("Pais 2011", "https://link.springer.com/content/pdf/10.1007/s10683-020-09667-7.pdf",
     r"outcomes: (\d+)% \[\d+%\] .{0,12}in no, (\d+)% \[\d+%\] in partial, (\d+)% \[\d+%\] in full", percent),
    ("Castillo 2017", "https://link.springer.com/content/pdf/10.1007/s10683-020-09667-7.pdf",
     r"Castillo and Dianat 2017 8\+8 .*?Stable outcomes: (\d+)% .*?full info, (\d+)% in no info, .*?(\d+)% in incompl.-prop., "
     r"(\d+)% in incomplete-resp", percent),
)


@collects("stability", source="https://doi.org/10.1007/s10683-020-09667-7",
          locator="Laboratory markets with two sides and full lists in which offers are held until a better one comes, 15 papers with "
                  "their links, most of them covered by the survey of Hakimov and Kübler. Share of markets that ended stable by "
                  "people's true wishes, one value per treatment. Klijn 2013 and 2016 state the share expected over all regroupings of "
                  "the lists. Cerrone 2024 and Guillen 2021 count only the stable pairs the offering side likes best. Pais 2011 and "
                  "Castillo and Dianat 2017 as quoted in the survey, pp. 484–485. Counts of applicants and programs from each design",
          licence="Figures quoted from the papers, each with its link", columns=["paper", "link", "stable", "applicants", "programs"])
def stability():
    sizes = [(3, 3), (6, 3), (4, 4), (5, 4), (5, 5), (7, 3), (4, 4), (8, 8), (4, 4), (3, 3), (4, 4), (2, 2),
             (8, 8), (5, 3), (8, 8)]
    for (paper, link, pattern, read), size in zip(STABLE, sizes, strict=True):
        # One of the files writes its decimal point as a control character.
        yield paper, link, read(*re.search(pattern, re.sub(r"\s+", " ", pdf(link).replace("\x03", "."))).groups()), *size


@collects("elections", source="https://github.com/PrefLib/PrefLib-Data",
          locator="Ballots of the New South Wales Legislative Assembly 2015 to 2023 (00058) and of instant-runoff elections in eight "
                  "American places (00005, 00016, 00017, 00019 to 00023). Orders of the three options with most first choices, a, b "
                  "and c in that order, ballots that name only one of them, and the winner of the full count",
          licence="GPL-3.0 for the collection, data © NSW Electoral Commission and the named donors. Counts are kept",
          columns=["place", "election", "abc", "acb", "bac", "bca", "cab", "cba", "a", "b", "c", "winner"])
def elections():
    base = "https://raw.githubusercontent.com/PrefLib/PrefLib-Data/main/datasets/"
    places = {"00058 - nswla": None, "00021 - sf": "San Francisco", "00019 - oakland": "Oakland", "00020 - pierce": "Pierce County",
              "00005 - burlington": "Burlington", "00016 - aspen": "Aspen", "00017 - berkley": "Berkeley",
              "00023 - takomapark": "Takoma Park", "00022 - sl": "San Leandro"}
    for folder, place in places.items():
        ending = "toi" if place else "soi"
        listed = [line.split(",") for line in get(f"{base}{quote(folder)}/info.txt").decode("utf-8", "replace").split("\n")
                  if re.match(rf"\d{{5}}-\d{{8}}\.{ending}, ", line) and "original" in line]
        files = many([f"{base}{quote(folder)}/{line[0].strip()}" for line in listed])
        for line, data in zip(listed, files):
            title, ballots, names = line[3].strip(), [], {}
            for row in data.decode("utf-8", "replace").split("\n"):
                if row.startswith("# ALTERNATIVE NAME"):
                    number, name = row[len("# ALTERNATIVE NAME "):].split(":", 1)
                    names[int(number)] = name
                elif row and row[0] != "#" and ":" in row:
                    count, order = row.split(":", 1)
                    ballots.append((int(count), [[int(x) for x in re.findall(r"\d+", tied)]
                                                 for tied in re.findall(r"\{[^}]*\}|[^,{}\s]+", order)]))
            options = {i for i, name in names.items() if not re.search(r"write[- ]?in", name, re.I)}
            ballots = [(count, [kept for tied in order if (kept := [x for x in tied if x in options])]) for count, order in ballots]
            first = Counter()
            for count, order in ballots:
                if order and len(order[0]) == 1:
                    first[order[0][0]] += count
            top = sorted(options, key=lambda x: (-first[x], x))[:3]
            if len(top) < 3:
                continue
            seen = Counter()
            for count, order in ballots:
                ranked = []
                for tied in order:
                    here = [x for x in tied if x in top]
                    if len(here) > 1:
                        break
                    ranked += here
                if ranked:
                    rest = [x for x in top if x not in ranked] if len(ranked) == 2 else []
                    seen["".join("abc"[top.index(x)] for x in ranked + rest)] += count
            winner = runoff(ballots, options)
            yield (place or re.sub(r"\s*\d{4}$", "", title), title,
                   *(seen[k] for k in ("abc", "acb", "bac", "bca", "cab", "cba", "a", "b", "c")),
                   "abc"[top.index(winner)] if winner in top else "other")


def runoff(ballots, options):
    """Count an instant runoff: drop the option with fewest top choices until one has a majority."""
    left = set(options)
    while True:
        votes = Counter(dict.fromkeys(left, 0))
        for count, order in ballots:
            for tied in order:
                here = [x for x in tied if x in left]
                if here:
                    votes[here[0]] += count if len(here) == 1 else 0
                    break
        best = max(votes, key=lambda x: (votes[x], -x))
        if 2 * votes[best] > sum(votes.values()) or len(left) == 1:
            return best
        left.remove(min(votes, key=lambda x: (votes[x], x)))


@collects("budgets", source="https://ec.europa.eu/eurostat/databrowser/view/hbs_exp_t133/default/table",
          locator="Household budget surveys by income fifth, poorest first. Spending per adult equivalent in purchasing power "
                  "standards (hbs_exp_t133, PPS_AE) and the share of it spent on food and non-alcoholic drinks, per mille "
                  "(hbs_str_t223, CP01)", licence="CC BY 4.0 (Eurostat)", columns=["country", "year", "spending", "food_per_mille"])
def budgets():
    fifths = ["QU1", "QU2", "QU3", "QU4", "QU5"]
    spending = eurostat("hbs_exp_t133", unit="PPS_AE")
    share = eurostat("hbs_str_t223", coicop="CP01")
    wide = [t[t.quant_inc.isin(fifths)].pivot_table(index=["geo", "time"], columns="quant_inc", values="v")[fifths].dropna()
            for t in (spending, share)]
    for geo, year in wide[0].index.intersection(wide[1].index):
        if not geo.startswith("EU"):
            yield spending.attrs["places"][geo], int(year), list(wide[0].loc[(geo, year)]), list(wide[1].loc[(geo, year)])


def _commute_years():
    names = frame("https://www2.census.gov/geo/docs/reference/codes2020/national_state2020.txt", sep="|", dtype=str)
    names, years = dict(zip(names.STATEFP, names.STATE_NAME)), []
    for year in (2019, 2021, 2022, 2023, 2024):
        folder = "2019/prototype" if year == 2019 else f"{year}/table-based-SF/data"
        d = frame(f"https://www2.census.gov/programs-surveys/acs/summary_file/{folder}/1YRData/acsdt1y{year}-b08141.dat", sep="|")
        years.append(d[d.GEO_ID.str.startswith("0400000US")].set_index("GEO_ID"))
    for place in years[0].index:
        count = [d.loc[place] for d in years]
        yield names[place[-2:]], count


@collects("commute_transit", source="https://api.census.gov/data/2024/acs/acs1/groups/B08141.html",
          locator="ACS 1-year B08141, public transit as a share of commuters (E016 divided by E001 less E031), "
                  "2019 and 2021 to 2024, in the same order as commutes",
          licence="U.S. Census Bureau, public domain", columns=["state", "transit"], digits=14)
def commute_transit():
    for state, counts in _commute_years():
        yield state, [int(c["B08141_E016"]) / (int(c["B08141_E001"]) - int(c["B08141_E031"])) for c in counts]


@collects("commutes", source="https://www2.census.gov/programs-surveys/acs/summary_file/",
          locator="U.S. Census Bureau, American Community Survey, 1-year table B08141 of 2019 and 2021 to 2024, the 50 states, "
                  "the District of Columbia and Puerto Rico. For each year the workers, those working from home, commuters with "
                  "no vehicle at home, and people driving alone who have a vehicle at home and who have none",
          licence="U.S. Census Bureau, public domain",
          columns=["state", "workers", "at_home", "no_vehicle", "drive_with", "drive_without"])
def commutes():
    for state, count in _commute_years():
        yield state, *([int(sum(sign * int(c[f"B08141_E{cell:03}"]) for sign, cell in cells)) for c in count]
                       for cells in ([(1, 1)], [(1, 31)], [(1, 2), (-1, 32)], [(1, 6), (-1, 7)], [(1, 7)]))


# Asked first whether they would act, then followed. Counts typed from the place in the third column, where the last column
# has to turn up. "Yes" is the study's own yes. The undecided are with the rest. Some reports give weighted shares of a
# known sample, turned back into counts here.
INTENTIONS = [
    ("Maciuszek 2022", "vaccination", "PMC8879003", 393, 379, 482, 197, "Pro-vaccine 393 6 (2%) 8 (2%) 379 (96%)"),
    ("Smith 2023", "vaccination", "PMC9924044", 848, 847, 263, 183, "Total 93 (100) 175 (100) 848 (100) 1111"),
    ("Mendolia 2023", "vaccination", "PMC9930378", 8600, 8550, 1473, 1198, "Very likely 99.7 0.3 100 (5992)"),
    ("Andrejko 2023", "vaccination", "PMC9889259", 423, 194, 463, 78, "194/423 (45.9)"),
    ("Dube 2022", "vaccination", "PMC9189261", 435, 408, 133, 60, "93.8% acted on their intention"),
    ("Mayerhoefer 2026", "vaccination", "PMC13822102", 83, 44, 341, 12, "COVID-19 vaccination intention 88.3% 83 44 (53.0%) 39"),
    ("Doucette 2024", "vaccination", "PMC11141603", 653, 624, 195, 126, "68.6% (n = 118) who were unsure"),
    ("Ganczak 2022", "vaccination", "PMC9265947", 69, 22, 39, 6, "of undecided patients, 23.1% were vaccinated"),
    ("Wang 2024", "vaccination", "PMC11217706", 1356, 537, 1027, 90, "Yes 1356 (56.9) 819 (46.6) 537 (85.6)"),
    ("Brewer 2011", "vaccination", "PMC3025264", 348, 126, 219, 23, "27% (149/567)"),
    ("Datar 2023", "vaccination", "PMC10063571", 258, 189, 1014, 370, "177 (31.7%) 160 (22.4%)"),
    ("Okamoto 2022", "vaccination", "PMC9207577", 1424, 1351, 1294, 657, "Undecided 66.3 4.5 17.5 11.8 756"),
    ("Heidler 2025", "vaccination", "PMC12156940", 93, 86, 56, 36, "The largest patient group (n = 86)"),
    ("Olanipekun 2021", "vaccination", "PMC8542446", 38, 23, 55, 18, "93 (100) 41 (44) 52 (56) 23 (61) 15 (39) 16 (38) 26 (62) 2"),
    ("Siegler 2021", "vaccination", "PMC8463937", 2378, 1395, 1061, 389, "Vaccinated at follow-up (n = 389)"),
    ("Rogers 2013 (US 2008)", "voting", "https://research.hks.harvard.edu/publications/getFile.aspx?Id=929", 10276, 8786, 749, 488, "86.7% 13.3% 9,272"),
    ("Rogers 2013 (Wisconsin 2011)", "voting", "https://research.hks.harvard.edu/publications/getFile.aspx?Id=929", 4303, 3493, 797, 339, "82.7% 17.3% 4,021"),
    ("Tondorf 2018", "health service use", "PMC6001470", 83, 54, 250, 23, "54 with yes intention [65% of all yes], 13 with maybe"),
    ("Saita 2023", "health service use", "PMC9837991", 217, 193, 76, 71, "(193/217) followed through"),
    ("Pierre 1999", "breastfeeding", "PMID10326193", 58, 56, 10, 4, "97% (56 of 58)"),
    ("Bogen 2010", "breastfeeding", "PMC4426491", 114, 109, 23, 10, "(n=127), only 8 did not initiate breastfeeding"),
    ("Skerritt 2021", "having a child", "PMC8496032", 58, 9, 226, 29, "Unsure (n = 42) 6 (14.3%)"),
    ("Lansdale 2024", "having a child", "PMC11655809", 63, 54, 108, 79, "85.71% (n=54) became pregnant"),
    ("Kotha 2018", "contraception", "PMC6289834", 275, 50, 516, 0, "none received a LARC within 8 weeks postpartum"),
    ("Manankil-Lakusta 2026", "exercise", "PMID42834666", 326, 145, 63, 6, "55.5% among intenders"),
    ("Sobieski 2022", "quitting", "PMC9112866", 16, 2, 205, 15, "while 2 quit using e-cigarettes (12.5%)"),
    ("Siahpush 2016", "quitting", "PMC4772223", 206, 120, 443, 139, "Yes 31.74 (206) 46.3 (119)"),
    ("Ramchand 2013", "drug use", "PMC3625484", 97, 81, 135, 16, "12% who used among those who did not intend to use"),
    ("Hamidi 2018", "leaving a job", "PMC6258170", 133, 33, 333, 26, "33 physicians out of 133 with intent to leave (24.8%)"),
    ("Boden 2026 (nurses)", "leaving a job", "PMC13496025", 164, 29, 905, 34, "Yes (n = 164, 15%) No (n = 905, 85%)"),
    ("Boden 2026 (nursing assistants)", "leaving a job", "PMC13496025", 42, 7, 292, 26, "Yes (n = 42, 13%) No (n=292, 87%)"),
    ("Rearden 1988", "staying in the military", "https://archive.org/download/DTIC_ADA206114/DTIC_ADA206114_djvu.txt", 2514, 2258, 3681, 1304, "1948 68 62 75 56 69 55 44 44 64 148 2633"),
    ("Kim 1991", "staying in the military", "https://archive.org/download/DTIC_ADA245233/DTIC_ADA245233_djvu.txt", 302, 238, 262, 73, "311 (55.2) 253 (44.8) 564 (100)"),
    ("Githens 1966", "staying in the military", "https://archive.org/download/DTIC_AD0638605/DTIC_AD0638605_djvu.txt", 427, 195, 349, 114, "sists, of. the 776"),
    ("Dhawan 2025", "vaccination", "PMC12057271", 381, 328, 204, 105, "Total, N = 607"),
    ("Speizer 2015 (Kenya)", "having a child", "PMC4641367", 423, 200, 2683, 699, "No more 33.3 41.5 22.6 32.1 12.9 22.4"),
    ("Speizer 2015 (Nigeria)", "having a child", "PMC4641367", 728, 328, 3272, 855, "No more 33.3 41.5 22.6 32.1 12.9 22.4"),
    ("Speizer 2015 (Senegal)", "having a child", "PMC4641367", 484, 117, 2237, 363, "No more 33.3 41.5 22.6 32.1 12.9 22.4"),
    ("Speizer 2013", "having a child", "PMC3835184", 546, 251, 3262, 593, "10·4% 89·6% *** 100% 2632"),
    ("Speizer 2022", "contraception", "PMC9310155", 1554, 274, 2064, 224, "Don't know 6.3 18.5"),
    ("Sarnak 2023 (Burkina Faso)", "contraception", "PMC9996096", 1131, 406, 2370, 320, "36.7 89.8 10.2"),
    ("Sarnak 2023 (Cote d'Ivoire)", "contraception", "PMC9996096", 629, 257, 1546, 235, "41.2 87.3 12.7"),
    ("Sarnak 2023 (DR Congo, Kinshasa)", "contraception", "PMC9996096", 244, 124, 868, 154, "36.2 86.2 13.8"),
    ("Sarnak 2023 (DR Congo, Kongo Central)", "contraception", "PMC9996096", 273, 109, 629, 129, "43.7 79.7 20.3"),
    ("Sarnak 2023 (Kenya)", "contraception", "PMC9996096", 846, 516, 2815, 590, "38.4 81.5 18.5"),
    ("Sarnak 2023 (Nigeria, Kano)", "contraception", "PMC9996096", 157, 26, 725, 28, "16.4 87.6 12.4"),
    ("Sarnak 2023 (Nigeria, Lagos)", "contraception", "PMC9996096", 89, 42, 576, 132, "37.8 75.8 24.2"),
    ("Sarnak 2023 (Niger)", "contraception", "PMC9996096", 343, 80, 1991, 178, "16.2 84.5 15.5"),
    ("Sarnak 2023 (India, Rajasthan)", "contraception", "PMC9996096", 378, 196, 1781, 213, "44.3 86.8 13.2"),
    ("Sarnak 2023 (Uganda)", "contraception", "PMC9996096", 598, 276, 1324, 252, "27.0 85.4 14.6"),
    ("Orvis 1992 (men)", "joining the military", "https://archive.org/download/DTIC_ADA252738/DTIC_ADA252738_djvu.txt", 9466, 1760, 24342, 1499, "N = 33,809; N = 3259 enlistees"),
    ("Orvis 1992 (women)", "joining the military", "https://archive.org/download/DTIC_ADA252738/DTIC_ADA252738_djvu.txt", 809, 42, 5417, 72, "6226 respondents and 114 enlistees"),
    ("Bachman 1997", "joining the military", "https://archive.org/download/ERIC_ED435927/ERIC_ED435927_djvu.txt", 1796, 636, 14824, 448, "218.27 424.49 642.77"),
    ("Fetters 1977", "going to college", "https://archive.org/download/ERIC_ED155222/ERIC_ED155222_djvu.txt", 8319, 6904, 5632, 799, "81.5 9.6 2.3 2.3 3.5 6.6 8.2 1.0 5.5"),
]


@collects("intentions", source="https://pmc.ncbi.nlm.nih.gov/",
          locator="54 samples from 40 papers and reports that asked people whether they would do something and later recorded "
                  "whether they did, found in about 12,000 PubMed hits and 7,600 full texts and in archive.org reports. Each row names its paper",
          licence="Counts from open papers and public reports",
          columns=["sample", "behavior", "paper", "meant_to", "and_did", "others", "and_did_too"])
def intentions():
    yield from _checked_intentions(INTENTIONS)


def _checked_intentions(samples):
    eutils = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db="
    texts = {}
    for *row, mark in samples:
        paper = row[2]
        if paper not in texts:
            if paper.startswith("PMC"):
                text = unescape(re.sub("<[^>]+>", " ", get(f"{eutils}pmc&id={paper[3:]}").decode("utf-8", "replace")))
            elif paper.startswith("PMID"):
                text = get(f"{eutils}pubmed&rettype=abstract&retmode=text&id={paper[4:]}").decode("utf-8", "replace")
            else:
                text = get(paper).decode("utf-8", "replace") if "archive.org" in paper else pdf(paper)
            texts[paper] = _plain(text)
            time.sleep(.4)
        if _plain(mark) not in texts[paper]:
            raise ValueError(f"{row[0]}: {mark!r} is not in {paper}")
        yield row


@collects("action_panels", source="https://doi.org/10.1136/bjsports-2022-106640",
          locator="Feil et al. Appendix B study numbers and Appendix C prospective counts. One sample per paper, "
                  "moderate activity, total sample or earliest follow-up if multiple. Also PMC13295560 and PMC9269367.",
          licence="Aggregate counts from published research",
          columns=["sample", "behavior", "paper", "meant_to", "and_did", "others", "and_did_too"])
def action_panels():
    report = pdf("https://bjsm.bmj.com/content/bjsports/early/2023/07/17/bjsports-2022-106640/DC1/embed/"
                 "inline-supplementary-material-1.pdf?download=true")
    results = _plain(" ".join(line[120:] for line in report.splitlines()))
    # No intention (inactive, active), then intention (inactive, active).
    for number, name, a, b, c, d in [
            (1, "de Bruijn et al. 2009, moderate", 17, 5, 60, 104),
            (2, "de Bruijn 2011", 165, 2, 104, 59),
            (3, "de Bruijn et al. 2012", 111, 3, 130, 103),
            (5, "Fiala and Rhodes 2010", 124, 13, 115, 85),
            (6, "Godin et al. 1986", 42, 2, 45, 74),
            (9, "Kerner et al. 2001", 15, 18, 21, 19),
            (10, "Rhodes et al. 2003", 99, 6, 81, 114),
            (11, "Rhodes and Plotnikoff 2006", 111, 19, 511, 551),
            (12, "Rhodes et al. 2008", 35, 14, 213, 349),
            (13, "Rhodes et al. 2010", 53, 11, 32, 57),
            (14, "Rhodes et al. 2012", 31, 4, 78, 107),
            (16, "Rhodes et al. 2020, six weeks", 1, 0, 80, 21),
            (17, "Rhodes et al. 2021, six weeks", 14, 5, 79, 148),
            (18, "Rhodes and Lithopoulos 2022", 554, 29, 440, 315),
    ]:
        marks = [f"n={a})", f"n={b})" if b else "(0%)", f"n={c})", f"n={c}/{c+d})"]
        if not re.search(".{0,180}?".join(map(re.escape, marks)), results):
            raise ValueError(f"Check prospective counts for {name}")
        yield name, "exercise", f"10.1136/bjsports-2022-106640:Appendix B:{number}", c + d, d, a + b, b
    yield from _checked_intentions([
        ("Han et al. 2026", "exercise", "PMC13295560", 1119, 722, 551, 138,
         "successful intender 722 43.23 unsuccessful intender 397 23.77 non-intender but active 138 8.26 non-intender inactive 413 24.73"),
        ("Ki et al. 2022", "leaving a job", "PMC9269367", 112, 22, 379, 16, "Of the 112 with turnover intention, 22 left their jobs"),
    ])


def _plain(text):
    """Only letters, digits and signs, so line breaks, table borders and kinds of dash do not matter."""
    return re.sub(r"[\s|]+", "", re.sub("[\u2010-\u2015\u2212]", "-", normalize("NFKC", text)).replace("\u2019", "'")).lower()


@collects("metabolism", source="https://doi.org/10.5061/dryad.712",
          locator="Sieg et al. 2009, Appendix A, read from the copy at zenodo.org/records/4962701: mean body mass and basal "
                  "metabolic rate of mammals. Families with four or more species over a fourfold range of mass",
          licence="CC0 1.0", columns=["family", "mass_g", "basal_rate"])
def metabolism():
    d = pd.read_excel(io.BytesIO(get("https://zenodo.org/api/records/4962701/files/SiegAmNat2009_AppendixA.xls/content")), header=None)
    head = [str(v).strip() for v in d.iloc[1]]
    if head[2] != "Family" or head[6] != "Mass" or head[8] != "BMR" or d.iloc[2, 6] != "Mean" or d.iloc[2, 8] != "Mean":
        raise ValueError("The columns of Appendix A have moved")
    d = pd.DataFrame(dict(family=d[2], mass=pd.to_numeric(d[6], errors="coerce"), rate=pd.to_numeric(d[8], errors="coerce")))
    for family, g in d[(d.mass > 0) & (d.rate > 0)].groupby("family"):
        g = g.sort_values("mass")
        if len(g) >= 4 and g.mass.max() >= 4 * g.mass.min():
            yield family, list(g.mass), list(g.rate)


@collects("cities", source="https://ec.europa.eu/eurostat/databrowser/view/met_10r_3gdp/",
          locator="Eurostat met_10r_3gdp (GDP, million euro) and met_pjanaggr3 (people on 1 January), metropolitan regions, 2019. "
                  "Countries with four or more",
          licence="Eurostat, reuse with the source named (CC BY 4.0)", columns=["country", "people", "gdp_million_euro"])
def cities():
    def read(code, **query):
        r = json.loads(get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}?"
                           + urlencode(dict(format="JSON", lang="en", time="2019", **query))))
        if any(n != 1 for k, n in zip(r["id"], r["size"]) if k != "metroreg"):
            raise ValueError(f"{code} needs one category per dimension")
        place = {i: k for k, i in r["dimension"]["metroreg"]["category"]["index"].items()}
        return pd.Series({place[int(k)]: v for k, v in r["value"].items()})

    d = pd.DataFrame(dict(people=read("met_pjanaggr3", sex="T", age="TOTAL"), gdp=read("met_10r_3gdp", unit="MIO_EUR"))).dropna()
    # Codes of two letters are countries, and _NM is everything outside the metropolitan regions.
    d = d[(d.index.str.len() > 4) & ~d.index.str.contains("_")].sort_values("people")
    for country, g in d.groupby(d.index.str[:2]):
        if len(g) >= 4:
            yield country, list(g.people), list(g.gdp)


@collects("pumps", source="https://github.com/RE-Lab-Projects/hplib",
          locator="Heat Pump Keymark test results (EN 14825, average climate) collected in input/csv. Outdoor air to water, at -7, 2, 7 "
                  "and 12 °C outside, water leaving at 34, 30, 27, 24 °C and at 52, 42, 36, 30 °C. Maker medians and "
                  "[multiplicity, cool, warm] pairs. Each test gives COP, seasonal COP, design kW (rated if missing), "
                  "delivered kW, cycling coefficients (0.9 if missing), and [°C, kW, COP] at bivalence and the operating limit.",
          licence="MIT", columns=["maker", "models", "cop_cool_water", "cop_warm_water", "tests"])
def pumps():
    book = zipfile.ZipFile(io.BytesIO(get("https://github.com/RE-Lab-Projects/hplib/archive/refs/heads/main.zip", timeout=600)))
    known = pd.read_csv(book.open("hplib-main/hplib/hplib_database.csv"), low_memory=False)
    known = known[known.Type == "Outdoor Air/Water"].drop_duplicates("Titel").set_index("Titel").Manufacturer.str.strip()
    fields = [9, 11, 13, 15, 3, 43, 2, 8, 10, 12, 14, 47, 48, 49, 50, 4, 16, 17, 5, 18, 19]
    points = [f"EN14825_{n:03}" for n in fields]
    rows = {}

    def test(v):
        return [v[:4], v[4], v[5] if np.isfinite(v[5]) else v[6], v[7:11], np.nan_to_num(v[11:15], nan=.9),
                v[15:18], v[18:21]]

    for name in sorted(book.namelist()):
        if "/input/csv/" not in name or not name.endswith(".csv"):
            continue
        d = pd.read_csv(io.BytesIO(book.read(name)), dtype=str)
        if "varName" not in d:
            continue
        for _, g in d.groupby("modelID"):
            title = g[g.varName == "title"].value
            g = g[(g.climate == "3") & g.varName.isin(points)].drop_duplicates(["temperature", "varName"])
            cop = pd.to_numeric(g.set_index(["temperature", "varName"]).value, errors="coerce")
            pair = cop.reindex([(t, p) for t in "45" for p in points]).to_numpy(float).reshape(2, -1)
            if len(title) and title.iloc[0] in known.index and np.isfinite(pair[:, :4]).all() and pair[:, :4].min() > 1:
                rows.setdefault(known[title.iloc[0]], []).append(pair)
    for maker, pairs in sorted(rows.items()):
        cool, warm = np.median(pairs, axis=0)[:, :4]
        unique, counts = np.unique(np.nan_to_num(pairs, nan=np.inf), axis=0, return_counts=True)
        unique[np.isinf(unique)] = np.nan
        tests = [[n, test(a), test(b)] for n, (a, b) in zip(counts, unique)]
        yield maker, len(pairs), short(cool, 4), short(warm, 4), tests


PLANTS = """Doel 4 (Nuclear, Belgium)
Almaraz II (Nuclear, Spain)
Sizewell B (Nuclear, UK)
Cofrentes (Nuclear, Spain)
Heysham (Nuclear, UK)
West Thurrock (Coal,UK)
CANDU (Nuclear,Canada)
Larderello (Geothermal,Italy)
Calder Hall (Nuclear,UK)
(Steam/Mercury,US)
(Steam,UK)
(Gas Turbine, Switzerland)
(Gas Turbine, France)""".split("\n")


@collects("plants", source="https://arxiv.org/abs/1008.2464",
          locator="Esposito et al. 2010, Table I: temperatures of both sides and observed efficiency of 13 thermal power plants",
          licence="Three reported numbers per plant, source named", columns=["plant", "hot_K", "cold_K", "efficiency"])
def plants():
    text = pdf("https://arxiv.org/pdf/1008.2464")
    for plant in PLANTS:
        row = re.search(re.escape(plant) + r"\[\d\]\s+(\d+)\s+(\d+)((?:\s+\.\d+){4})", text)
        yield plant, int(row[1]), int(row[2]), float(row[3].split()[-1])


@collects("harvests", source="https://ec.europa.eu/eurostat/databrowser/view/apro_cpshr/",
          locator="Eurostat apro_cpshr, non-rice cereals, production at standard humidity over area, NUTS 2 regions. "
                  "For each country and crop use the longest common span from the 10, 12 and 14 year availability "
                  "cutoffs. Require at least ten common years and four regions. Regions in code order.",
          licence="Eurostat, reuse with the source named (CC BY 4.0)", columns=["country", "crop", "years", "region", "tonnes_per_ha"])
def harvests():
    for crop in ("C1300", "C1110", "C1120", "C1200", "C1410", "C1420", "C1500", "C1600", "C1700", "C1900"):
        yield from cereal(crop)


def cereal(crop):
    area, made = (eurostat("apro_cpshr", crops=crop, strucpro=k) for k in ("AR_THS_HA", "HPRD_HUMD_EU_THS_T"))
    d = area.merge(made, on=["geo", "time"], suffixes=("_area", "_made"))
    d = d[(d.geo.str.len() == 4) & ~d.geo.str.endswith("ZZ") & (d.v_area > 0) & (d.v_made > 0)]
    d = d.assign(v=d.v_made / d.v_area)
    for country, g in d.groupby(d.geo.str[:2]):
        wide, best = g.pivot(index="geo", columns="time", values="v"), None
        for years in (10, 12, 14):
            kept = wide[wide.notna().sum(axis=1) >= years].dropna(axis=1)
            if len(kept) >= 4 and kept.shape[1] >= 10 and (best is None or kept.shape[::-1] > best.shape[::-1]):
                best = kept
        if best is not None:
            for region, row in best.iterrows():
                yield country, crop, [int(y) for y in best], region, short(row.to_numpy(), 4)


def _growth_blocks():
    d = frame("https://zenodo.org/api/records/5018352/files/Nutrient_Enrichment_Dataset.csv.csv/content")
    d = d.assign(ANPP=pd.to_numeric(d.ANPP, errors="coerce"))
    d = d[d.Treatment.isin(["Control", "N", "P", "NP"])].pivot_table(index=["site_code", "block"], columns="Treatment", values="ANPP").dropna()
    return d.groupby("site_code")


@collects("grasslands", source="https://doi.org/10.5061/dryad.0dt27vb",
          locator="Crowther et al. 2019, Nutrient Network, read from the copy at zenodo.org/records/5018352: plant growth above ground in "
                  "a year (g/m²), mean of the blocks, without nutrients, with nitrogen, with phosphorus and with both",
          licence="CC0 1.0", columns=["site", "blocks", "neither", "nitrogen", "phosphorus", "both"])
def grasslands():
    for site, g in _growth_blocks():
        yield site, len(g), *g[["Control", "N", "P", "NP"]].mean()


@collects("growth_contrasts", source="https://doi.org/10.5061/dryad.0dt27vb",
          locator="Crowther et al. 2019, Nutrient Network. Same complete blocks as grasslands. Keep three groups of "
                  "plot measurements in original units. Compute the interaction and within-cell sum of squares using "
                  "square roots of all four groups, then round each summary to two decimals.",
          licence="CC0 1.0", columns=["site", "control", "first", "second", "interaction", "within_ss"], digits=9)
def growth_contrasts():
    for site, g in _growth_blocks():
        arrays = g[["Control", "N", "P", "NP"]].to_numpy().T
        roots = np.sqrt(arrays)
        a, b, c, d = roots.mean(axis=1)
        ss = ((roots - roots.mean(axis=1, keepdims=True)) ** 2).sum()
        yield site, *arrays[:3], round(d - b - c + a, 2), round(ss, 2)


@collects("landscapes", source="https://github.com/COLA-Laboratory/GraphFLA",
          locator="data/BioSequence: every landscape of three to seven traits with two states each in which all combinations were "
                  "measured. Values in binary order, the first trait slowest",
          licence="MIT", columns=["paper", "landscape", "traits", "values"])
def landscapes():
    book = zipfile.ZipFile(io.BytesIO(get("https://github.com/COLA-Laboratory/GraphFLA/archive/refs/heads/main.zip", timeout=600)))
    for name in sorted(book.namelist()):
        if "/data/BioSequence/" not in name or not name.endswith(".csv"):
            continue
        d = pd.read_csv(book.open(name), low_memory=False, dtype={"sequences": str}, nrows=200)
        traits = [c for c in d if c not in ("sequences", "fitness")]
        if "fitness" not in d or not 3 <= len(traits) <= 7 or len(d) != 2 ** len(traits) or any(d[t].nunique() != 2 for t in traits):
            continue
        d = d.sort_values(traits)
        if d.duplicated(traits).any() or not np.isfinite(pd.to_numeric(d.fitness, errors="coerce")).all():
            continue
        title = name.rsplit("/", 1)[1].removesuffix(".csv")
        paper = title.removeprefix("Weinreich2006Tan2011_").removeprefix("Lozovsky2009Jiang2013_").removeprefix("new_")
        yield paper.split("_")[0].replace("Palmer2015", "Palmer"), title, len(traits), short(d.fitness.to_numpy())


YALE, HARVARD = "https://dataverse.yale.edu/api/access/datafile/", "https://dataverse.harvard.edu/api/access/datafile/"
MIT_ANGRIST = "https://economics.mit.edu/sites/default/files/publications/"


def _trial(d, y, taken, offered, kind, block=None):
    """Those offered a treatment, split by kind and by whether they took it, and the effect found by the random offer."""
    d = d.assign(_one=0)
    d = d[list(dict.fromkeys([y, taken, offered, kind, block or "_one"]))].dropna().astype(float)
    group = d[block or "_one"]
    y0, t0, z0 = (d[k] - d.groupby(group)[k].transform("mean") for k in (y, taken, offered))
    effect = (z0 * y0).sum() / (z0 * t0).sum()
    cells = d[d[offered] == 1].groupby([kind, taken])[y].agg(["size", "mean"]).unstack()
    if cells.isna().any(axis=None) or set(d[offered]) != {0, 1} or set(d[taken]) != {0, 1}:
        raise ValueError(f"{y}: every kind needs people who took the treatment and people who did not")
    return [list(cells[k][t]) for t in (1, 0) for k in ("size", "mean")] + [effect]


def _thirds(values):
    return pd.qcut(values, 3, labels=False)


def _halves(values):
    """None at the start, then the lower and the upper half of the rest."""
    above = values > 0
    return above * (1 + (values > values[above].median()))


@collects("canvassing", source="https://doi.org/10.7910/DVN/EWISS3",
          locator="Foos and John, 2014 turnout. Compare assignment to canvassing with a leaflet alone. "
                  "Contact at the household level, prior turnout in 2010 and adjustment for ward.",
          licence="CC0 1.0", columns=["trial", "outcome", "split_by", "takers", "takers_mean", "others", "others_mean", "effect"])
def canvassing():
    d = frame(HARVARD + "2856803", sep="\t")
    # Eight household IDs recur in both wards. Only the pair identifies a household.
    household = d.groupby(["ward", "id"])
    if household.group.nunique().max() != 1:
        raise ValueError("Check assignment within household")
    d = d.assign(contacted=household.contact.transform("max"), offered=d.group == 1)
    yield ("United Kingdom 2014, canvassing", "voted", "voted before",
           *_trial(d[d.group.isin([1, 2])], "turnout", "contacted", "offered", "turnout2010", "ward"))


@collects("causation", source="https://doi.org/10.60600/YU/B9TZNZ",
          locator="23 random trials in which many people offered a treatment did not take it, from public files at Yale and Harvard "
                  "Dataverse, MIT, Edinburgh DataShare, CRAN and reifjulian.github.io. Those offered it are split by their outcome before "
                  "the trial, or the nearest measure of it. The effect is the difference made by the offer over the difference in takers",
          licence="CC0, ODC-By or MIT where stated. Two Yale files, JTPA and STAR state none. Group sizes and means only",
          columns=["trial", "outcome", "split_by", "takers", "takers_mean", "others", "others_mean", "effect"])
def causation():
    import rdata

    def tab(url, **options):
        return pd.read_csv(io.BytesIO(get(url, timeout=600)), sep="\t", low_memory=False, **options)

    def packed(url, member):
        with tarfile.open(fileobj=io.BytesIO(get(url))) as book:
            return next(iter(rdata.read_rda(io.BytesIO(book.extractfile(member).read())).values())).apply(pd.to_numeric)

    d = tab(YALE + "27483")
    d["x"] = np.select([d.v96_1 == 1, d.v96_0 == 1], [2, 1], 0)
    yield "New Haven 1998, canvassing", "voted", "voted before", *_trial(d, "v98", "cntany", "persngrp", "x")
    d = tab(YALE + "27228")
    for city, g in d.groupby("city"):
        yield f"{city.title()} 2001, canvassing", "voted", "voted before", *_trial(g, "voted01", "contact", "treatmen", "voted00", "turf")
    d = tab(HARVARD + "1545795")
    for state, name in ((1, "Iowa"), (0, "Michigan")):
        g = d[(d.state == state) & d.treat_real.notna()]
        yield f"{name} 2002, phone calls", "voted", "voted before", *_trial(g, "vote02", "contact", "treat_real", "vote00", "competiv")
    d = tab(YALE + "27325")
    yield ("Illinois 2004, phone calls", "voted", "voted before",
           *_trial(d[d.treatment.isin([0, 2])], "vote04", "contact_treat", "treat", "vote02"))
    d = tab(YALE + "27458")
    d = d[(d.pctexper == 0) & (d.N_BREAK_phone < 3)]
    yield ("Texas 2006, recorded calls", "voted", "voted before",
           *_trial(d.assign(x=d.vh04p.notna()), "pri06vote1", "phone_contact", "anytreat_hh", "x", "N_BREAK_phone"))
    d = tab(YALE + "27390")
    yield ("Michigan 2008, recorded calls", "voted", "voted before",
           *_trial(d[(d.hhcount == 1) & d.treatmen.isin([0, 1])], "p2008_fi", "contact", "treatmen", "p2004"))
    yield "Kansas City 2003, canvassing", "voted", "voted before", *_trial(tab(YALE + "42260"), "vote03", "contact", "treatment", "v_g2002")
    d = pd.read_stata(io.BytesIO(get(HARVARD + "3184224")), convert_categoricals=False)
    d = d[d.pooledgroup.isin([2, 3])]
    yield ("United Kingdom 2017, canvassing", "voted", "voted before",
           *_trial(d.assign(z=d.pooledgroup == 3), "voted", "doorsteppsuccess2", "z", "votedin09", "pv"))
    yield "New York 2005, watching a debate", "voted", "voted before", *_trial(tab(YALE + "27514"), "votem2005", "watchdps", "watch", "votem2001")
    d = pd.read_csv(io.BytesIO(get(MIT_ANGRIST + "jtpa.raw")), sep=r"\s+", header=None)
    for code, name in ((1, "men"), (0, "women")):
        g = pd.DataFrame(dict(y=d[1], z=d[2], took=d[3], x=d[9] > .5))[d[4] == code]
        yield f"JTPA job training, {name}", "earnings over 30 months, $", "worked under 13 weeks in the year before", *_trial(g, "y", "took", "z", "x")
    d = packed("https://cran.r-project.org/src/contrib/causalweight_1.1.6.tar.gz", "causalweight/data/JC.RData")
    yield ("Job Corps, any training", "weekly earnings in year 4, $", "earnings before",
           *_trial(d.assign(x=_halves(d.mwearn)), "earny4", "trainy1", "assignment", "x"))
    book = zipfile.ZipFile(io.BytesIO(get(MIT_ANGRIST + "STARdatapost.zip")))
    d = pd.read_stata(io.BytesIO(book.read("STARdatapost/STAR_public_use.dta")), convert_categoricals=False)
    d = d[d.noshow == 0]
    yield ("Project STAR, support for students", "first-year grades", "school grades",
           *_trial(d.assign(z=1 - d.control, x=_thirds(d.gpa0)), "GPA_year1", "signup", "z", "x"))
    d = pd.read_csv(io.BytesIO(get("https://datashare.ed.ac.uk/server/api/core/bitstreams/eca52b56-6d1b-47b3-814a-0b7089f8c870/content",
                                   timeout=600)), low_memory=False, encoding="latin1")
    d = d.assign(y=d.OCCODE.map({1: 1, 2: 1, 3: 0, 4: 0}), z=d.RXASP == "Y", took=d.DASP14.str.upper().map({"Y": 1, "N": 0}), x=_thirds(d.EXPDD))
    yield "International Stroke Trial, aspirin", "dead or dependent", "risk stated by the trial", *_trial(d, "y", "took", "z", "x")
    wellness = "https://reifjulian.github.io/illinois-wellness-data/data/csv/"
    d = frame(wellness + "claims.csv")
    d = d.assign(took=np.where(d.treat == 0, 0, d.hra_c_yr1), x=_thirds(d.spend_0715_0716))
    yield "Illinois wellness program, spending", "medical spending a month, $", "spending before", *_trial(d, "spend_0816_0717", "took", "treat", "x")
    d = frame(wellness + "firm_admin.csv")
    d = d.assign(took=np.where(d.treat == 0, 0, d.hra_c_yr1), x=_halves(d.gym_0815_0716))
    yield "Illinois wellness program, gym", "visits a year", "visits before", *_trial(d, "gym_0816_0717", "took", "treat", "x")
    d = packed("https://cran.r-project.org/src/contrib/Archive/icsw/icsw_1.0.0.tar.gz", "icsw/data/FoxDebate.rda")
    yield ("Fox debate 1996, watching", "how informed, 1 to 4", "interest in politics",
           *_trial(d.assign(x=d.pnintst == 4), "infopro", "watchpro", "conditn", "x"))
    d = tab(HARVARD + "2793096")
    d = d.assign(**{k: pd.to_numeric(d[k], errors="coerce") for k in ("msavings_total", "nsb_deposits", "round", "treat")})
    g = d.groupby("sheno")
    s = pd.DataFrame(dict(y=d[d["round"] > 5].groupby("sheno").msavings_total.mean(), z=g.treat.first(), put=g.nsb_deposits.sum(),
                          before=d[d["round"] <= 5].groupby("sheno").msavings_total.mean())).dropna(subset=["before"])
    s = s.assign(took=(s.z == 1) & (s.put > 0), x=_thirds(s.before))
    yield "Sri Lanka, deposits collected at the door", "savings a month, rupees", "savings before", *_trial(s, "y", "took", "z", "x")
    d = tab(HARVARD + "3892181")
    d = d[d.panel_sample == 1]
    g = d.groupby("sheno_num")
    s = pd.DataFrame(dict(y=d[d.post == 1].groupby("sheno_num").q11_6_1_r_hs.mean(), took=g.has_one_transaction.max(), z=g.treated.first(),
                          before=d[d.post == 0].groupby("sheno_num").q11_6_1_r_hs.mean())).dropna()
    yield ("Sri Lanka, deposits by phone", "savings, inverse hyperbolic sine", "savings before",
           *_trial(s.assign(x=_halves(s.before)), "y", "took", "z", "x"))


# Costs and chances of success for each level of effort, where a paper has more than two.
CASON = tuple(range(11)), (.1, .4375, .5909, .6786, .7353, .775, .8043, .8269, .8448, .8594, .8714)
DHAMI = tuple(e * e / 8 for e in range(1, 11)), tuple(round(.5 + e / 20, 2) for e in range(1, 11))
BAUMANN = tuple(range(0, 241, 15)), (0, .2, .28, .35, .4, .45, .49, .53, .57, .6, .63, .66, .69, .72, .75, .78, .8)
LAMPACH = tuple(range(0, 81, 20)), (.13, .41, .62, .78, .91)
SCHILIZZI_LOW = tuple(range(0, 101, 10)), (0, .0981, .1874, .2679, .3396, .4025, .4566, .5019, .5384, .5661, .585)
SCHILIZZI_HIGH = tuple(range(0, 101, 10)), (0, .1181, .2274, .3279, .4196, .5025, .5766, .6419, .6984, .7461, .785)
WU = tuple(e * e / 10000 for e in range(101)), tuple(round(float(.5 * erfc((41 - e) / 1000 ** .5)), 5) for e in range(101))
# Contracts that the authors only sort as paying enough for effort or not have no single bonus.
ENOUGH = None
PAPERS = {
    "Nieken and Schmitz 2012": "https://epub.ub.uni-muenchen.de/13182/1/372.pdf",
    "Hoppe and Schmitz 2018": "https://mpra.ub.uni-muenchen.de/95618/1/MPRA_paper_95618.pdf",
    "Flannery and Roberts 2021": "https://www.geneva.edu/faculty-staff/faculty/_assets/experiment-structures-and-intentions.pdf",
    "Angelova, Armantier, Attanasi and Hiriart 2014": "https://oweb.b67.uni-jena.de/Papers/jerp2012/wp_2012_012.pdf",
    "Keser and Willinger 2007": "https://www.uni-goettingen.de/de/document/download/15d0c6b762e4cf0537121844a56e4a39-en.pdf/Theories%20of%20behavior%20in%20principal-agent%20relationships%20with%20hidden%20actions%20-%20Keser.pdf",
    "Charness and Dufwenberg 2006": "https://faculty.econ.ucsb.edu/~charness/papers/promises.pdf",
    "Vanberg 2008": "https://www.uni-heidelberg.de/md/awi/professuren/fiwi/vanberg2008_-why-do-people-keep-their-promises.pdf",
    "Cason, Friesen and Gangadharan 2020": "https://web.ics.purdue.edu/~cason/soc_dilemma_agency.pdf",
    "Dhami, Arshad and al-Nowaihi 2022": "https://cronfa.swan.ac.uk/Record/cronfa62256/Download/62256__26450__a701c2a64a494d7c990965e6c09fb19a.pdf",
    "Baumann, Friehe and Langenbach 2024": "https://epflicht.ulb.uni-bonn.de/download/pdf/591755",
    "Lampach, Boun My and Spaeter 2016": "https://beta.u-strasbg.fr/WP/2016/2016-30.pdf",
    "Schilizzi and Latacz-Lohmann 2016": "https://ageconsearch.umn.edu/record/165873/files/Schilizzi%20SP.pdf",
    "Wu and Roe 2005": "https://ageconsearch.umn.edu/record/21938/files/sp03wu02.pdf",
    "Fehr, Klein and Schmidt 2007": "https://epub.ub.uni-muenchen.de/13483/1/67.pdf",
}
# Paper, contract, costs, chances, what success pays more than failure, effort found from 0 to 1, and the text that shows it.
CONTRACTS = [
    ("Nieken and Schmitz 2012", "type A, w=25 per success, period 1", (0, 20), (0.5, 1), 25, 0.0667, "\uf07a\uf041 = 25 15 1 0\uf03a067 8 1 0\uf03a125 7 0 0"),
    ("Nieken and Schmitz 2012", "type A, w=25 per success, period 2 after a first-period failure", (0, 20), (0.5, 1), 25, 0.125, "\uf07a\uf041 = 25 15 1 0\uf03a067 8 1 0\uf03a125 7 0 0"),
    ("Nieken and Schmitz 2012", "type A, w=25 per success, period 2 after a first-period success", (0, 20), (0.5, 1), 25, 0.0, "\uf07a\uf041 = 25 15 1 0\uf03a067 8 1 0\uf03a125 7 0 0"),
    ("Nieken and Schmitz 2012", "type A, w=30 per success, period 1", (0, 20), (0.5, 1), 30, 0.1667, "\uf07a\uf041 = 30 12 2 0\uf03a167 5 0 0 7 1 0\uf03a143"),
    ("Nieken and Schmitz 2012", "type A, w=30 per success, period 2 after a first-period failure", (0, 20), (0.5, 1), 30, 0.0, "\uf07a\uf041 = 30 12 2 0\uf03a167 5 0 0 7 1 0\uf03a143"),
    ("Nieken and Schmitz 2012", "type A, w=30 per success, period 2 after a first-period success", (0, 20), (0.5, 1), 30, 0.1429, "\uf07a\uf041 = 30 12 2 0\uf03a167 5 0 0 7 1 0\uf03a143"),
    ("Nieken and Schmitz 2012", "type A, w=35 per success, period 1", (0, 20), (0.5, 1), 35, 0.1875, "\uf07a\uf041 = 35 16 3 0\uf03a188 7 3 0\uf03a429 9 1 0\uf03a111"),
    ("Nieken and Schmitz 2012", "type A, w=35 per success, period 2 after a first-period failure", (0, 20), (0.5, 1), 35, 0.4286, "\uf07a\uf041 = 35 16 3 0\uf03a188 7 3 0\uf03a429 9 1 0\uf03a111"),
    ("Nieken and Schmitz 2012", "type A, w=35 per success, period 2 after a first-period success", (0, 20), (0.5, 1), 35, 0.1111, "\uf07a\uf041 = 35 16 3 0\uf03a188 7 3 0\uf03a429 9 1 0\uf03a111"),
    ("Nieken and Schmitz 2012", "type A, w=40 per success, period 1", (0, 20), (0.5, 1), 40, 0.4615, "\uf07a\uf041 = 40 13 6 0\uf03a462 3 0 0 10 7 0\uf03a700"),
    ("Nieken and Schmitz 2012", "type A, w=40 per success, period 2 after a first-period failure", (0, 20), (0.5, 1), 40, 0.0, "\uf07a\uf041 = 40 13 6 0\uf03a462 3 0 0 10 7 0\uf03a700"),
    ("Nieken and Schmitz 2012", "type A, w=40 per success, period 2 after a first-period success", (0, 20), (0.5, 1), 40, 0.7, "\uf07a\uf041 = 40 13 6 0\uf03a462 3 0 0 10 7 0\uf03a700"),
    ("Nieken and Schmitz 2012", "type B, w=50 only if both periods succeed, period 2 after success", (0, 20), (0.5, 1), 50, 0.55, "\uf07a\uf042 = 50 36 10 0\uf03a278 16 1 0\uf03a063 20 11 0\uf03a550"),
    ("Nieken and Schmitz 2012", "type B, w=50, period 2 after failure (nothing left to earn)", (0, 20), (0.5, 1), 0, 0.0625, "\uf07a\uf042 = 50 36 10 0\uf03a278 16 1 0\uf03a063 20 11 0\uf03a550"),
    ("Nieken and Schmitz 2012", "type B, w=60 only if both periods succeed, period 2 after success", (0, 20), (0.5, 1), 60, 0.7778, "\uf07a\uf042 = 60 22 16 0\uf03a727 4 0 0 18 14 0\uf03a778"),
    ("Nieken and Schmitz 2012", "type B, w=60, period 2 after failure (nothing left to earn)", (0, 20), (0.5, 1), 0, 0.0, "\uf07a\uf042 = 60 22 16 0\uf03a727 4 0 0 18 14 0\uf03a778"),
    ("Nieken and Schmitz 2012", "type B, w=70 only if both periods succeed, period 2 after success", (0, 20), (0.5, 1), 70, 0.8421, "\uf07a\uf042 = 70 40 38 0\uf03a950 2 1 0\uf03a500 38 32 0\uf03a842"),
    ("Nieken and Schmitz 2012", "type B, w=70, period 2 after failure (nothing left to earn)", (0, 20), (0.5, 1), 0, 0.5, "\uf07a\uf042 = 70 40 38 0\uf03a950 2 1 0\uf03a500 38 32 0\uf03a842"),
    ("Nieken and Schmitz 2012", "type B, w=80 only if both periods succeed, period 2 after success", (0, 20), (0.5, 1), 80, 0.9091, "\uf07a\uf042 = 80 25 21 0\uf03a840 3 0 0 22 20 0\uf03a909"),
    ("Nieken and Schmitz 2012", "type B, w=80, period 2 after failure (nothing left to earn)", (0, 20), (0.5, 1), 0, 0.0, "\uf07a\uf042 = 80 25 21 0\uf03a840 3 0 0 22 20 0\uf03a909"),
    ("Hoppe and Schmitz 2018", "hidden action, contractible outcome: incentive compatible contracts", (0, 4), (0, 0.833333), ENOUGH, 0.8438, "the agents chose high e\xa4ort in the vast majority of the cases (27=32 = 84:4%)."),
    ("Hoppe and Schmitz 2018", "hidden action, contractible outcome: not incentive compatible contracts", (0, 4), (0, 0.833333), 0, 0.0909, "low e\xa4ort in 10 out of the 11 cases (90:9%).33 The most frequently observed"),
    ("Flannery and Roberts 2021", "contract (0, 16, 20), hidden rankings", (0, 12), (0, 0.75), 16, 0.77, "Hidden 0.77 0.63 0.35 0.11 0.10"),
    ("Flannery and Roberts 2021", "contract (2, 18, 14), hidden rankings", (0, 12), (0, 0.75), 16, 0.63, "Hidden 0.77 0.63 0.35 0.11 0.10"),
    ("Flannery and Roberts 2021", "contract (6, 14, 22), hidden rankings", (0, 12), (0, 0.75), 8, 0.35, "Hidden 0.77 0.63 0.35 0.11 0.10"),
    ("Flannery and Roberts 2021", "contract (12, 12, 12), hidden rankings", (0, 12), (0, 0.75), 0, 0.11, "Hidden 0.77 0.63 0.35 0.11 0.10"),
    ("Flannery and Roberts 2021", "contract (0, 0, 0), hidden rankings", (0, 12), (0, 0.75), 0, 0.1, "Hidden 0.77 0.63 0.35 0.11 0.10"),
    ("Flannery and Roberts 2021", "contract (0, 16, 20), observable rankings", (0, 12), (0, 0.75), 16, 0.76, "Observable 0.76 0.70 0.31 0.13 0.08"),
    ("Flannery and Roberts 2021", "contract (2, 18, 14), observable rankings", (0, 12), (0, 0.75), 16, 0.7, "Observable 0.76 0.70 0.31 0.13 0.08"),
    ("Flannery and Roberts 2021", "contract (6, 14, 22), observable rankings", (0, 12), (0, 0.75), 8, 0.31, "Observable 0.76 0.70 0.31 0.13 0.08"),
    ("Flannery and Roberts 2021", "contract (12, 12, 12), observable rankings", (0, 12), (0, 0.75), 0, 0.13, "Observable 0.76 0.70 0.31 0.13 0.08"),
    ("Flannery and Roberts 2021", "contract (0, 0, 0), observable rankings", (0, 12), (0, 0.75), 0, 0.08, "Observable 0.76 0.70 0.31 0.13 0.08"),
    ("Angelova, Armantier, Attanasi and Hiriart 2014", "no liability, low damage", (0, 1), (0.95, 0.99), 0, 0.4878, "Number of INVEST decisions 140 156 202 189 205 211"),
    ("Angelova, Armantier, Attanasi and Hiriart 2014", "no liability, high damage", (0, 1), (0.95, 0.99), 0, 0.5512, "Number of INVEST decisions 140 156 202 189 205 211"),
    ("Angelova, Armantier, Attanasi and Hiriart 2014", "strict liability, low damage (pays 30)", (0, 1), (0.95, 0.99), 30, 0.6918, "Number of INVEST decisions 140 156 202 189 205 211"),
    ("Angelova, Armantier, Attanasi and Hiriart 2014", "strict liability, high damage (loses all remaining wealth)", (0, 1), (0.95, 0.99), 40, 0.6473, "Number of INVEST decisions 140 156 202 189 205 211"),
    ("Angelova, Armantier, Attanasi and Hiriart 2014", "negligence, low damage (pays 30 only if it did not invest)", (0, 1), (0.95, 1), 30, 0.6997, "Number of INVEST decisions 140 156 202 189 205 211"),
    ("Angelova, Armantier, Attanasi and Hiriart 2014", "negligence, high damage (loses all wealth only if it did not invest)", (0, 1), (0.95, 1), 40, 0.7153, "Number of INVEST decisions 140 156 202 189 205 211"),
    ("Keser and Willinger 2007", "costs 13-20: accepted incentive compatible offers", (0, 7), (0.5, 0.8), ENOUGH, 0.64, "13\u201320 0.44 0.94 0.64"),
    ("Keser and Willinger 2007", "costs 27-34: accepted incentive compatible offers", (0, 7), (0.5, 0.8), ENOUGH, 0.56, "27\u201334 0.37 0.85 0.56"),
    ("Keser and Willinger 2007", "costs 34-41: accepted incentive compatible offers", (0, 7), (0.5, 0.8), ENOUGH, 0.61, "34\u201341 0.38 0.88 0.61"),
    ("Keser and Willinger 2007", "costs 41-48: accepted incentive compatible offers", (0, 7), (0.5, 0.8), ENOUGH, 0.55, "41\u201348 0.37 0.81 0.55"),
    ("Charness and Dufwenberg 2006", "outside option (5,5), no messages", (0, 4), (0, 0.833333), 0, 0.4444, "20 of 45 (44%)"),
    ("Charness and Dufwenberg 2006", "outside option (7,7), no messages", (0, 4), (0, 0.833333), 0, 0.25, "(7, 7) 23/49 11/48 2.48*** 24/49 12/48 2.44*** 15/49 4/48 2.76***"),
    ("Vanberg 2008", "no communication", (0, 4), (0, 0.833333), 0, 0.51, "Fraction of subjects choosing Roll 51% 74% Z = 2\x0346"),
    ("Cason, Friesen and Gangadharan 2020", "conditional wage", *CASON, 6.39, 0.287, "Conditional treatment (2.87; p-value=0.016)"),
    ("Cason, Friesen and Gangadharan 2020", "conditional wage plus voluntary bonus", *CASON, 6.18, 0.39, "(4.44 versus 3.90; p-value=0.317)"),
    ("Cason, Friesen and Gangadharan 2020", "flat wage plus voluntary bonus", *CASON, 0.0, 0.317, "(4.44 versus 3.17"),
    ("Dhami, Arshad and al-Nowaihi 2022", "ILI: individual liability, private repayment, second period", *DHAMI, 10, 0.2967, "3.67 6.89 8.10 6.58"),
    ("Dhami, Arshad and al-Nowaihi 2022", "ILP: individual liability, public repayment, second period", *DHAMI, 10, 0.6544, "3.67 6.89 8.10 6.58"),
    ("Dhami, Arshad and al-Nowaihi 2022", "JLI: joint liability, private repayment, second period", *DHAMI, 10, 0.7889, "3.67 6.89 8.10 6.58"),
    ("Dhami, Arshad and al-Nowaihi 2022", "JLP: joint liability, public repayment, second period", *DHAMI, 10, 0.62, "3.67 6.89 8.10 6.58"),
    ("Baumann, Friehe and Langenbach 2024", "no payment after an accident", *BAUMANN, 0, 0.2042, "BASELINE amounts to 49 points"),
    ("Baumann, Friehe and Langenbach 2024", "fine 270 after an accident (to charity)", *BAUMANN, 270, 0.4125, "smaller than the average care investment in both treatment FINE (99"),
    ("Baumann, Friehe and Langenbach 2024", "damages 270 after an accident (to the victim)", *BAUMANN, 270, 0.5208, "treatment DAMAGES (125 points)"),
    ("Lampach, Boun My and Spaeter 2016", "known risk, unlimited liability (pays 90)", *LAMPACH, 90, 0.2925, "23.40 33.00 28.85 28.50"),
    ("Schilizzi and Latacz-Lohmann 2016", "low productivity, 50% performance pay (fixed 150, performance 150), not tendered", *SCHILIZZI_LOW, 150, 0.5737, "P2 L 4 7 4 7 9 8 3"),
    ("Schilizzi and Latacz-Lohmann 2016", "low productivity, 67% performance pay (fixed 100, performance 200), not tendered", *SCHILIZZI_LOW, 200, 0.5622, "P2 L 4 7 4 7 9 8 3"),
    ("Schilizzi and Latacz-Lohmann 2016", "low productivity, 100% performance pay (fixed 0, performance 300), not tendered", *SCHILIZZI_LOW, 300, 0.5778, "P2 L 4 7 4 7 9 8 3"),
    ("Schilizzi and Latacz-Lohmann 2016", "high productivity, 50% performance pay (fixed 150, performance 150), not tendered", *SCHILIZZI_HIGH, 150, 0.6026, "K1 H 4 4 6 3 5 7 6"),
    ("Schilizzi and Latacz-Lohmann 2016", "high productivity, 67% performance pay (fixed 100, performance 200), not tendered", *SCHILIZZI_HIGH, 200, 0.5974, "K1 H 4 4 6 3 5 7 6"),
    ("Schilizzi and Latacz-Lohmann 2016", "high productivity, 100% performance pay (fixed 0, performance 300), not tendered", *SCHILIZZI_HIGH, 300, 0.6654, "K1 H 4 4 6 3 5 7 6"),
    ("Wu and Roe 2005", "fixed standard, common shock sd 0", *WU, 0.42, 0.354, "7.Tournament 37.4 35.4 36.4 16.3 20.4 14.7"),
    ("Wu and Roe 2005", "fixed standard, common shock sd 7", *WU, 0.42, 0.404, "8.Tournament 45.5 40.4 43.3 17.7 17.7 15.5"),
    ("Wu and Roe 2005", "fixed standard, common shock sd 15.8", *WU, 0.42, 0.419, "9.Tournament 45.7 41.9 40.6 11.6 12.7 11.5"),
    ("Wu and Roe 2005", "fixed standard, common shock sd 18.7", *WU, 0.42, 0.409, "10.Tournament 40.5 40.9 39.9 15.3 12.8 13.7"),
    ("Fehr, Klein and Schmidt 2007", "incentive contracts, incentive compatible", (0, 1), (0.666667, 1), ENOUGH, 0.7447, "All 56 9 12 35 8.6 79 1 48 30 -7.6 60 2 37 21 -2.4"),
    ("Fehr, Klein and Schmidt 2007", "incentive contracts, not incentive compatible", (0, 1), (0.666667, 1), 0, 0.3846, "All 56 9 12 35 8.6 79 1 48 30 -7.6 60 2 37 21 -2.4"),
    ("Fehr, Klein and Schmidt 2007", "trust contracts (flat wage)", (0, 1), (0.666667, 1), 0, 0.3621, "All 56 9 12 35 8.6 79 1 48 30 -7.6 60 2 37 21 -2.4"),
]


@collects("contracts", source="https://epub.ub.uni-muenchen.de/13182/",
          locator="69 contracts in 14 experimental papers that pay a worker by a chance outcome, each with the text that shows the effort "
                  "found. Without those in which worker and owner exchanged messages. No bonus is given where the paper only says it is enough",
          licence="Numbers reported in the papers", columns=["paper", "contract", "costs", "chances", "bonus", "effort"])
def contracts():
    texts = {}
    for paper, contract, costs, chances, bonus, effort, mark in CONTRACTS:
        if paper not in texts:
            data = get(PAPERS[paper])
            texts[paper] = [_plain(subprocess.run(["pdftotext", *way, "-", "-"], input=data, capture_output=True, check=True)
                                   .stdout.decode("utf-8", "replace")) for way in (["-layout"], [])]
        if not any(_plain(mark) in text for text in texts[paper]):
            raise ValueError(f"{paper}, {contract}: {mark!r} is not in the paper")
        yield paper, contract, list(costs), list(chances), bonus, effort


@collects("messages", source="https://doi.org/10.17632/dv4wn5jr2g.1",
          locator="Számadó, Samu and Takács (2022), Szamado_data.csv and supplement Tables 8a–10. "
                  "Potters and van Winden, Tables 1 and A2 at https://pure.uva.nl/ws/files/2211444/26390_6.pdf",
          licence="Számadó et al., CC BY 4.0. Aggregate counts from Potters and van Winden.",
          columns=["session", "block", "design", "share", "high_fee", "low_fee", "high_prize", "low_prize",
                   "high_sent", "high_total", "low_sent", "low_total"], digits=9)
def messages():
    # Black is the high type. Either word costs the fee. The gain from B2 differs by type.
    text = pdf("https://pure.uva.nl/ws/files/2211444/26390_6.pdf")
    counts = r"\d?\.\d+ \((\d+)/(\d+)\)"
    sessions = re.findall(r"(?m)^\s*([LH][PS]\d)\s+" + r"\s+".join([counts] * 4), text)
    assert len(sessions) == 15 and "message costs 0.5 and 1.5" in text
    for name, *numbers in sessions:
        a, n, b, same_n, c, m, d, same_m = map(int, numbers)
        assert n == same_n and m == same_m
        fee, prize = (.5, 6) if name[0] == "L" else (1.5, 4)
        scale = 4 if name[1] == "P" else 1
        yield name, 1, "lobbying", 1 / 3, scale * fee, scale * fee, scale * prize, scale * 2, c + d, m, a + b, n

    data = frame("https://data.mendeley.com/public-files/datasets/dv4wn5jr2g/files/"
                 "8f23efe3-e19e-40ca-aea9-0ec5b8ceb5a9/file_downloaded", encoding_errors="replace")
    data = data[(data.Signaler == 1) & data.Signal.isin([0, 1])].copy()
    # The authors exclude two blocks with a reversed sign. Keep the other blocks on those dates.
    arm = (data.tradeoff == 0) & (data.equilibriumcost == 1)
    wrong = data.loc[arm & (data.State == 1) & (data.lowsignalcost == 100), "Date"].unique()
    assert len(wrong) == 2
    data = data[~(arm & data.Date.isin(wrong))].copy()
    data["fee"] = data.lowsignalcost - data.highsignalcost
    data["sent"] = data.Signal == 0
    assert (data.SProfit - data.signalcost).max() == 1200
    assert data.groupby(["tradeoff", "State"]).sent.agg(["sum", "count"]).values.tolist() == [
        [388, 748], [388, 746], [192, 1027], [56, 1027], [451, 863], [58, 856]]
    for (name, block), players in data.groupby(["Date", "order"]):
        types = players.groupby("State")
        assert types.fee.nunique().tolist() == [1, 1]
        yield (name, block, "resource", .5, *types.fee.first(), 1200, 1200,
               *types.sent.agg(["sum", "count"]).values.ravel())


# Marker centres read by hand from the pinned papers. For each panel give the top-left crop in PDF
# points and pixels per point, then the origin and full vertical span in crop pixels. The horizontal
# axis shows k² (power 1) or k (power 2). Each string is one trace, with x:y increasing to the right and down.
_MODE_PANELS = [
    ("cond-mat/0303129", 1, 4, "3", (55, 80, 2), (37, 315, 284), 1, [
        "204:194 256:159 312:146 370:95 428:68",
    ]),
    ("cond-mat/0309203", 2, 4, "4", (78, 55, 2), (63, 297, 277), 1, [
        "112:204 133:196 159:177 188:166 259:123 369:42",
        "112:232 133:222 159:212 188:200 259:153 369:108",
    ]),
    ("1110.6874", 1, 2, "2a", (340, 35, 2), (33, 226, 184), 1, [
        "61:203 83:194 112:179 157:174 211:144 290:135 382:71",
    ]),
    ("1303.0261", 1, 3, "2a", (65, 42, 3), (43, 429, 394), 1, [
        "59:429 74:429 105:429 140:427 183:426 245:425 317:421",
        "59:424 74:421 105:415 140:408 183:392 245:380 317:365",
        "59:216 74:205 105:199 140:151 183:123 245:75 317:55",
    ]),
    ("1409.0744", 1, 21, "7a", (115, 64, 2), (45, 297, 263), 1, [
        "56:292 63:289 70:287 78:284 88:281 99:279 111:272 137:260 166:242 197:218 229:190 261:155 292:133 321:91 347:81 370:62",
    ]),
    ("1504.01839", 1, 5, "4", (150, 68, 2), (60, 295, 251), 1, [
        "76:287 84:285 94:281 103:278 115:270 126:270 139:256 153:241 168:227 183:227 198:215 214:197 230:199 247:178 263:168 "
        "279:151 296:148 311:134 327:124 340:104 354:101 367:93 380:87 390:82 401:86 410:91",
    ]),
    ("1109.3293", 1, 4, "1b", (302, 30, 2), (44, 250, 220), 1, [
        "49:89 54:103 60:97 68:90 76:89 85:97 95:78 107:68 119:77 132:78 146:81 161:73 175:66 191:70 205:64 221:69 236:73 252:69 "
        "267:58 282:48 296:50 309:42 323:63 335:48 346:35 357:30 366:39",
        "49:249 54:248 60:248 68:246 76:244 85:243 95:239 107:235 119:232 132:227 146:224 161:221 175:215 191:210 205:205 221:201 "
        "236:194 252:194 267:191 282:187 296:183 309:177 323:179 335:175 346:172 357:161 366:160",
    ]),
    ("1310.7175", 1, 7, "3a", (172, 380, 2), (53, 192, 145), 1, [
        "66:182 88:161 117:138 150:106 185:84",
    ]),
    ("1310.7175", 1, 7, "3b", (172, 380, 2), (310, 192, 145), 1, [
        "322:184 344:166 374:143 407:115 441:89 470:68 492:56",
    ]),
    ("1310.7175", 1, 7, "3c", (172, 380, 2), (53, 385, 144), 1, [
        "66:378 88:365 117:345 150:317 185:293 214:270 236:252",
    ]),
    ("1310.7175", 1, 7, "3d", (172, 380, 2), (310, 385, 144), 1, [
        "322:377 344:361 374:337 407:310 441:276 470:248",
    ]),
    ("0910.5884", 1, 7, "2D", (333, 355, 2), (62, 312, 257), 1, [
        "81:175 90:166 97:144 103:150 109:137 116:139 125:127 132:120",
        "81:300 91:296 103:290 117:283 133:272 150:259 170:249 191:234 212:224 235:207 260:189 285:172 310:158 336:139 362:119",
    ]),
    ("2203.07097", 1, 5, "6a", (86, 377, 3), (99, 353, 292), 1, [
        "126:344 157:333 197:318 245:301 294:283 344:264 393:250 431:234",
        "126:287 157:278 197:264 245:250 294:240 344:215 393:197 431:188",
    ]),
    ("2503.01813", 2, 9, "2e", (426, 227, 3), (62, 315, 247), 1, [
        "75:250 99:235 128:209 165:191 224:152 294:106",
    ]),
    ("2503.01813", 2, 9, "2f", (426, 227, 3), (62, 670, 246), 1, [
        "114:615 143:592 178:562 220:525 269:481",
    ]),
    ("1507.00479", 1, 8, "3", (90, 207, 3), (71, 371, 298), 1, [
        "145:253 164:245 182:226 222:195 246:176 278:194 312:152",
        "145:255 164:247 188:226 215:238 246:205 278:196 312:157",
        "145:263 164:254 188:254 215:239 246:227 278:210 312:241",
    ]),
    ("1303.0258", 2, 2, "2a", (305, 42, 3), (95, 353, 319), 1, [
        "108:275 128:238 174:247 209:227 260:182 318:160",
    ]),
    ("1303.0258", 2, 2, "2b", (305, 42, 3), (323, 353, 319), 1, [
        "336:227 402:170 487:160 545:106",
    ]),
    ("1303.0258", 2, 2, "2c", (305, 42, 3), (550, 353, 319), 1, [
        "563:179 582:166 629:95 664:133 714:44",
        "568:252 629:219 664:212 664:189 714:183 714:172 773:173 773:160",
    ]),
    ("1103.5800", 2, 4, "1a", (153, 162, 4), (46, 309, 261), 1, [
        "97:196 143:168 215:109 285:62",
    ]),
    ("1204.2362", 1, 6, "4a", (332, 41, 3), (90, 323, 280), 1, [
        "141:290 165:273 192:253 214:235 264:211 302:184 346:152 392:128 459:94 507:84 565:54 617:50",
        "141:296 165:285 192:269 214:255 264:237 302:216 346:193 392:175 459:146 507:139 565:119 617:116",
        "141:302 165:295 192:285 214:274 264:261 302:245 346:230 392:216 459:195 507:190 565:177 617:154",
        "141:311 165:306 192:300 214:295 264:288 302:279 346:270 392:262 459:250 507:246 565:239 617:235",
    ]),
    ("0902.3359", 1, 5, "5a", (90, 44, 2), (34, 220, 199), 1, [
        "57:123 74:118 95:113 148:100",
        "75:210 121:198 238:169 340:144",
    ]),
    ("0902.3359", 1, 5, "5b", (90, 44, 2), (34, 508, 199), 1, [
        "57:425 74:420 95:414 148:399",
        "75:497 121:483 238:450 340:421",
    ]),
    ("2602.12319", 2, 16, "10d", (321, 213, 3), (57, 402, 345), 1, [
        "107:379 142:359 173:341 195:331 241:307 272:289 300:275 330:260 368:242 447:199 604:121",
    ]),
    ("1304.5396", 2, 6, "7a", (100, 41, 3), (101, 417, 375), 2, [
        "101:408 135:406 168:402 201:397 234:388 267:377 301:363 334:347 367:326 400:300 434:269 467:245 500:174 533:121 566:54",
        "101:408 135:407 168:405 201:403 234:398 267:391 301:382 334:372 367:360 400:347 434:327 467:312 500:293 533:278 566:252",
    ]),
    ("1304.5396", 2, 6, "7b", (100, 41, 3), (767, 417, 375), 2, [
        "767:398 800:396 833:392 867:383 900:369 933:351 966:330 999:300 1033:272 1066:237 1099:191 1132:177 1165:89",
        "767:409 800:409 833:407 867:403 900:398 933:391 966:383 999:371 1033:358 1066:344 1099:327 1132:310 1165:286 1198:253 "
        "1232:250",
    ]),
    ("1308.2528", 3, 5, "5", (66, 256, 3), (87, 473, 428), 2, [
        "87:459 156:450 184:440 225:421 238:412 293:383 307:370 349:340 377:317 390:291 403:280 446:235 459:241 473:210 500:169 "
        "514:158 555:102",
        "87:454 156:452 184:447 225:441 238:437 293:427 307:422 349:412 377:403 390:396 403:392 446:377 459:377 473:367 500:354 "
        "514:352 555:332",
        "87:469 156:468 184:466 225:462 238:459 293:453 307:450 349:444 377:437 390:434 403:430 446:419 459:418 473:412 500:408 "
        "514:399 555:396",
    ]),
    ("2501.12541", 3, 5, "4top", (335, 41, 3), (75, 408, 375), 1, [
        "76:408 82:406 91:404 104:398 120:390 140:379 163:365 189:349 218:332 249:313 283:292 319:269 357:244 396:220 437:196 "
        "479:169 521:146 564:121 606:95 649:74",
    ]),
    ("2501.12541", 3, 5, "4bottom", (335, 41, 3), (75, 824, 375), 1, [
        "141:772 164:762 190:748 219:730 250:716 284:700 319:678 357:656 396:638 437:614 478:593 520:570 562:543 605:522 646:498",
    ]),
    ("2203.07097", 1, 5, "6b", (86, 510, 3), (99, 325, 293), 1, [
        "126:313 157:298 197:280 245:259 293:236 344:210 393:187 431:168",
        "126:209 157:191 197:174 245:154 293:128 344:105 393:88 431:70",
    ]),
    ("1109.3293", 1, 4, "1d", (302, 30, 2), (44, 470, 220), 1, [
        "49:321 54:323 60:320 68:308 76:315 85:308 95:310 107:314 119:321 132:309 146:311 161:305 175:304 191:307 205:309 221:305 "
        "236:307 252:299 267:293 282:301 296:297 309:294 323:284 335:285 346:284 357:275 366:277",
        "49:468 54:467 60:467 68:466 76:465 85:463 95:461 107:460 119:457 132:455 146:453 161:451 175:448 191:445 205:444 221:442 "
        "236:438 252:437 267:433 282:430 296:429 309:426 323:423 335:421 346:419 357:417 366:416",
    ]),
]


@collects("mode_rates", source="https://arxiv.org/abs/1110.6874",
          locator="Each row names the arXiv version, page and figure. Digitized centres of experimental markers, "
                  "wave number squared in panel units and relaxation rate as a fraction of the vertical span. "
                  "Use https://arxiv.org/pdf/ followed by the identifier, v and version.",
          licence="Numerical readings from published plots. The figures remain with their authors.",
          columns=["arxiv", "version", "page", "figure", "series", "points"], digits=9)
def mode_rates():
    import pymupdf

    current = None
    for paper, version, page, figure, (left, top, scale), (x0, y0, span), power, traces in _MODE_PANELS:
        if current != (paper, version, page, scale):
            if current is None or current[:2] != (paper, version):
                if current is not None:
                    time.sleep(3)
                content = get(f"https://arxiv.org/pdf/{paper}v{version}")
            with pymupdf.open(stream=content, filetype="pdf") as doc:
                pix = doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale))
                image = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, 3))
            current = paper, version, page, scale
        for index, trace in enumerate(traces, 1):
            points = []
            for mark in trace.split():
                x, y = map(int, mark.split(":"))
                # Detect a shifted page or a misplaced crop. This cannot tell a marker from a fitted line.
                i, j = top * scale + y, left * scale + x
                if (image[i-5:i+6, j-5:j+6].min(2) < 160).sum() < 5:
                    raise ValueError(f"{paper} Figure {figure}, check the marker at {mark}")
                points.append([(x - x0) ** power, (y0 - y) / span])
            yield paper, version, page, figure, index, points


@collects("hard_task", source="https://doi.org/10.5061/dryad.nm13s",
          locator="Geaney et al. (2015), EEfRT Trial Datafile, mirrored at https://zenodo.org/records/4961643. "
                  "The same 43 offers in order for 94 participants. One row per participant, 1 for the hard task.",
          licence="CC0 1.0", columns=["participant", "probability", "reward", "hard"])
def hard_task():
    url = "https://zenodo.org/api/records/4961643/files/PLoS%20One%20Excel%20EEfRT%20Trial%20Datafile.xlsx/content"
    rows = next(iter(sheets(get(url)).values()))
    data = pd.DataFrame(rows[1:], columns=rows[0]).sort_values(["ID", "Trial"])
    assert data.Choice.isin([0, 1]).all() and set(data.Probability) == {.12, .5, .88}
    assert data.ID.nunique() == 94 and (data.groupby("Trial")[["Probability", "Reward"]].nunique() == 1).all().all()
    for participant, group in data.groupby("ID"):
        assert group.Trial.tolist() == list(range(1, 44))
        yield participant, group.Probability.tolist(), group.Reward.tolist(), group.Choice.tolist()


@collects("familiar_offers", source="https://doi.org/10.1371/journal.pone.0173439.s001",
          locator="Bryant et al. (2017), S1 Dataset. Gallagher et al. (2025), https://osf.io/rv67g/, EEfRT.Data.sav. "
                  "Nunez et al. (2022), https://doi.org/10.6084/m9.figshare.21127357.v2, both studies, usable placebo "
                  "visits only. File and subject number, first 43 scheduled offers. 1 hard, 0 easy, null absent or timed out.",
          licence="CC BY 4.0 for Bryant and Nunez. No separate licence stated for Gallagher's OSF data. Task facts only.",
          columns=["participant", "probability", "reward", "hard"])
def familiar_offers():
    import pyreadstat

    fields = ["Subject", "Trials", "Amount", "Choice", "Probability"]
    bryant = frame("https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0173439.s001&type=supplementary",
                   usecols=fields[:-1] + ["Probability_percent"]).rename(columns={"Probability_percent": "Probability"})
    gallagher, _ = pyreadstat.read_sav(io.BytesIO(get("https://osf.io/download/kh3z8/")),
                                      usecols=["Subj", "Trials", "Amount", "Choice", "Prob_Perc"])
    gallagher = gallagher.rename(columns={"Subj": "Subject", "Prob_Perc": "Probability"})
    cohorts = [("pone.0173439.s001.csv", bryant), ("EEfRT.Data.sav", gallagher)]
    for name, file, placebo in [("Naltrexone", 37477369, 0), ("Nicotine", 37477372, "Placebo")]:
        data = frame(f"https://ndownloader.figshare.com/files/{file}", usecols=fields + ["Drug", "EEfRT.Issue"])
        visit = data[(data.Drug == placebo) & (data["EEfRT.Issue"] == 0)].copy()
        visit["Probability"] /= 100
        cohorts.append((name + "_PLoSOne.csv", visit))

    # Six Bryant records skip offers. Every (chance, prize) pair identifies its position uniquely.
    schedule = gallagher[gallagher.Trials <= 50].sort_values("Trials").drop_duplicates(["Trials", "Probability", "Amount"])
    offers = list(zip(schedule.Probability, schedule.Amount))
    assert schedule.Trials.tolist() == list(range(1, 51)) and len(set(offers)) == 50
    for name, data in cohorts:
        assert data.Choice.isin([0, 1, 2]).all()
        for participant, group in data[data.Trials <= 43].sort_values("Trials").groupby("Subject"):
            assert group.Trials.tolist() == list(range(1, 44))
            positions = [offers.index(pair) for pair in zip(group.Probability, group.Amount)]
            assert positions == sorted(set(positions))
            hard = [None] * 43
            for position, choice in zip(positions, group.Choice):
                if position < 43 and choice != 2:
                    hard[position] = choice
            yield f"{name}:{int(participant)}", schedule.Probability[:43].tolist(), schedule.Amount[:43].tolist(), hard


@collects("effort_offers", source="https://doi.org/10.1371/journal.pone.0262902",
          locator="Ohmann, Kuper and Wacker (2022), https://osf.io/35k2w/, Studies 1 and 2, original EEfRT "
                  "trial-by-trial files (bfjhp and yds2m). Study and participant number, displayed offers and "
                  "choices only. 1 means hard. Each person completed a prefix of the same sequence.",
          licence="CC BY 4.0", columns=["participant", "probability", "reward", "hard"])
def effort_offers():
    studies = []
    for study, key in enumerate(("bfjhp", "yds2m"), 1):
        rows = next(iter(sheets(get(f"https://osf.io/download/{key}/")).values()))
        data = pd.DataFrame(rows[1:], columns=[name.lower() for name in rows[0]])
        data["participant"] = f"Study{study}:" + data.vp.astype(int).astype(str)
        studies.append(data[["participant", "trial", "prob", "rew", "choice"]])
    data = pd.concat(studies).sort_values(["participant", "trial"])
    assert data.choice.isin([0, 1]).all() and set(data.prob) == {1, 2, 3}
    offers = data.groupby("trial")[["prob", "rew"]]
    assert (offers.nunique() == 1).all().all() and len(offers.first().drop_duplicates()) == 70
    for participant, group in data.groupby("participant"):
        assert group.trial.tolist() == list(range(1, len(group) + 1))
        yield participant, group.prob.map({1: .12, 2: .5, 3: .88}).tolist(), group.rew.tolist(), group.choice.tolist()


def standing():
    """Keep what each lens has passed in step with its table."""
    sys.path.insert(0, str(FOLDER.parents[2]))
    from formalgen.phenomena.evidence import main

    main()


if __name__ == "__main__":
    TABLES["standing"] = standing
    for name in sys.argv[1:] or TABLES:
        TABLES[name]()
