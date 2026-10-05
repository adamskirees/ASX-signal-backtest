"""Open a spreadsheet file into {sheet name: list of rows (list of strings)}, whatever its real format.

The broker exports named .xls are usually Excel 2003 XML ("SpreadsheetML"); some are real .xlsx;
genuine old binary .xls is supported too if xlrd is installed. The format is detected from the
file's contents, not its extension.
"""
from __future__ import annotations

from pathlib import Path

SS_NS = "urn:schemas-microsoft-com:office:spreadsheet"


def _cell(v) -> str:
    if v is None:
        return ""
    if hasattr(v, "strftime"):
        return v.strftime("%Y-%m-%d %H:%M:%S") if hasattr(v, "hour") else v.strftime("%Y-%m-%d")
    return str(v).strip()


def read_workbook(path: Path | str) -> dict[str, list[list[str]]]:
    p = Path(path)
    head = p.read_bytes()[:8]
    if head[:2] == b"PK":                                   # .xlsx (zip)
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        out = {ws.title: [[_cell(v) for v in r] for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}
        wb.close()
        return out
    if head[:4] == b"\xd0\xcf\x11\xe0":                     # binary .xls (OLE)
        import xlrd
        book = xlrd.open_workbook(str(p))
        out = {}
        for sh in book.sheets():
            rows = []
            for i in range(sh.nrows):
                row = []
                for c in sh.row(i):
                    if c.ctype == xlrd.XL_CELL_DATE:
                        row.append(_cell(xlrd.xldate.xldate_as_datetime(c.value, book.datemode)))
                    elif c.ctype == xlrd.XL_CELL_NUMBER and float(c.value).is_integer():
                        row.append(str(int(c.value)))
                    else:
                        row.append(_cell(c.value))
                rows.append(row)
            out[sh.name] = rows
        return out
    from lxml import etree                                    # Excel 2003 XML
    root = etree.fromstring(p.read_bytes().lstrip(), parser=etree.XMLParser(recover=True, huge_tree=True))
    if root is None:
        raise ValueError(f"{p.name}: not a spreadsheet")
    out = {}
    for ws in root.iter(f"{{{SS_NS}}}Worksheet"):
        rows = []
        for r in ws.iter(f"{{{SS_NS}}}Row"):
            row: list[str] = []
            for c in r.iter(f"{{{SS_NS}}}Cell"):
                idx = c.get(f"{{{SS_NS}}}Index")
                if idx:
                    row += [""] * (int(idx) - 1 - len(row))
                d = c.find(f"{{{SS_NS}}}Data")
                row.append("" if d is None else "".join(d.itertext()).strip())
            rows.append(row)
        out[ws.get(f"{{{SS_NS}}}Name")] = rows
    if not out:
        raise ValueError(f"{p.name}: no worksheets found")
    return out
