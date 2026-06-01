"""TigerGraph Savanna connection helper — used by all Phase 4+ scripts.

Auth flow: POST /gsql/v1/tokens with secret → JWT → TigerGraphConnection(apiToken=jwt)
pyTigerGraph's built-in getToken() uses an older endpoint incompatible with TG 4.2.x.
"""
import os
import requests
import pyTigerGraph as tg
from dotenv import load_dotenv

load_dotenv()

TG_HOST = os.environ["TG_HOST"]
TG_PORT = os.environ.get("TG_PORT", "443")
TG_USERNAME = os.environ.get("TG_USERNAME", "tigergraph")
TG_SECRET = os.environ["TG_SECRET"]
TG_GRAPHNAME = os.environ.get("TG_GRAPHNAME", "GraphRAG_Pubmed")


def get_token() -> str:
    r = requests.post(
        f"{TG_HOST}:{TG_PORT}/gsql/v1/tokens",
        json={"secret": TG_SECRET},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["token"]


def get_conn(graphname: str = None) -> tg.TigerGraphConnection:
    """Return an authenticated TigerGraphConnection.

    Pass graphname=None to connect without a specific graph (useful for schema ops).
    """
    jwt = get_token()
    return tg.TigerGraphConnection(
        host=TG_HOST,
        restppPort=TG_PORT,
        gsPort=TG_PORT,
        graphname=graphname or TG_GRAPHNAME,
        username=TG_USERNAME,
        tgCloud=True,
        apiToken=jwt,
    )
