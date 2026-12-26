"""Portal-only Milfoil. The edge authenticates every request on a private network."""

from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import re
from threading import RLock

from formalgen import fence, milfoil as solvers

from . import library
from .inquiry import Inquiry
from .providers import Providers
from .research_settings import Research
from .sharing import Shares, members
from .sync import Repositories
from .workbench import Handler, Workbench

HOST = "milfoil.autonom.io"


class Workspace(Research):
    hosted = True
    home = "index.html"

    def __init__(self, path, shares):
        self.shares = shares
        path.mkdir(mode=0o700, exist_ok=True)
        self.user = path.name
        super().__init__(path, Providers(path / "accounts"))
        self.inquiry = Inquiry(path / "desk.sqlite", responder=self, monitored=True)
        self.repositories = Repositories(self.inquiry, path / "desk.sqlite", self.user)
        self.workbench = Workbench(events=self.inquiry.events)

    def account_label(self):
        member = members(self.shares.data).get(self.user)
        label = "@" + member["login"] if member else "GitHub"
        return label + " · " + self.user


class PortalHandler(Handler):
    def local(self):
        ids = self.headers.get_all("X-Portal-User-ID", [])
        if (len(ids) != 1 or not re.fullmatch(r"[1-9][0-9]{0,19}", ids[0])
                or self.headers.get_all("Host") != [HOST]
                or self.headers.get_all("Origin", ["https://" + HOST]) != ["https://" + HOST]
                or (self.command == "POST"
                    and self.headers.get_all("Sec-Fetch-Site", ["same-origin"]) != ["same-origin"])):
            return False
        self.workspace = self.server.workspace(ids[0])
        return True

    def end_headers(self):
        if hasattr(self, "workspace"):
            self.send_header("X-Milfoil-User", self.workspace.user)
        super().end_headers()


class PortalServer(ThreadingHTTPServer):
    def __init__(self, address, data):
        self.data = Path(data)
        self.shares = Shares(self.data)
        self.users = {}
        self.lock = RLock()
        super().__init__(address, PortalHandler)

    def workspace(self, user):
        with self.lock:
            if user not in self.users:
                self.users[user] = Workspace(self.data / user, self.shares)
            return self.users[user]

    def server_close(self):
        super().server_close()
        self.shares.db.close()
        for workspace in self.users.values():
            workspace.providers.cancel()
            workspace.repositories.close()
            workspace.inquiry.db.close()


if __name__ == "__main__":
    os.umask(0o077)
    # Each claim runs in a process of its own, so one that never settles stops alone and every desk goes on answering.
    solvers.FENCED = True
    fence.start()
    library.lenses()  # A library folder without files stops the desk here, before a question meets it.
    with PortalServer(("0.0.0.0", 8766), "/data") as server:
        server.serve_forever()
