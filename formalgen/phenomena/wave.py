"""Wave propagation and interference."""

from math import cos, pi

from . import compare, finite_inputs


SPEC = {
    "title": "Wave propagation and interference",
    "native": "Two coherent plane waves of equal amplitude travel different distances in one medium.",
    "relation": "Phase difference = 2π ΔL/λ. Intensity relative to one path = 4 cos²(π ΔL/λ).",
    "inputs": {"wavelength": "m", "difference": "m signed path difference"},
    "outputs": {"relative_intensity": "ratio to one path", "fringe_order": "signed path difference in wavelengths"},
    "domain": "Positive wavelength and at most one million wavelengths of path difference. Equal "
              "source phase, no attenuation.",
    "example": {"wavelength": 0.5, "difference": 0.25},
    "transfers": [{
        "target": "Acoustic interference",
        "mapping": "Use sound wavelength and distance difference from two synchronized speakers.",
        "limit": "Same pressure amplitude at the receiver. Ignore reflections and average over whole periods.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/8-03sc-physics-iii-vibrations-and-waves-fall-2016/resources/lecture-videos/",
    ],
}


@finite_inputs(SPEC)
def predict(wavelength, difference):
    if wavelength <= 0 or abs(difference / wavelength) > 1e6:
        raise ValueError(SPEC["domain"])
    order = difference / wavelength
    return dict(relative_intensity=4 * cos(pi * (order % 1)) ** 2, fringe_order=order)


def checks():
    return [
        compare("Constructive peak", predict(2, 2)["relative_intensity"], 4,
                method="sum two equal amplitudes before squaring"),
        compare("Destructive minimum", predict(2, -1)["relative_intensity"], 0,
                method="opposite signed waveforms cancel"),
        compare("Speakers in quadrature", predict(4, 1)["relative_intensity"], 2,
                method="sum squared orthogonal pressure components"),
    ]
