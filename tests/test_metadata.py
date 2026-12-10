"""Unit tests for pure-Python RIFF/RF64 BWF/iXML/LIST-INFO WAV metadata and UCS v8.2.1 parsing."""

from __future__ import annotations

import struct
from pathlib import Path

from foleymatch.metadata import extract_audio_metadata, parse_ucs_filename, parse_wav_chunks


def _pack_chunk(fourcc: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if (len(payload) & 1) else b""
    return struct.pack("<4sI", fourcc, len(payload)) + payload + pad


def _build_bext_payload(description: str, originator: str, date: str = "2025-05-01") -> bytes:
    buf = bytearray(612)
    desc_b = description.encode("utf-8")[:256]
    orig_b = originator.encode("utf-8")[:32]
    date_b = date.encode("ascii")[:10]
    buf[0 : len(desc_b)] = desc_b
    buf[256 : 256 + len(orig_b)] = orig_b
    buf[320 : 320 + len(date_b)] = date_b
    struct.pack_into("<QH", buf, 338, 48000, 1)
    coding = b"A=PCM,F=96000,W=24,M=stereo"
    buf[602 : 602 + len(coding)] = coding
    return bytes(buf)


def _build_list_info_payload(entries: list[tuple[bytes, str]]) -> bytes:
    body = bytearray(b"INFO")
    for tag, val in entries:
        # Intentionally include odd-length payloads to exercise RIFF word alignment.
        raw = val.encode("utf-8") + b"\x00"
        body.extend(_pack_chunk(tag, raw))
    return bytes(body)


def test_riff_wav_bext_ixml_list_info_priority_and_odd_alignment(tmp_path: Path) -> None:
    fmt_chunk = _pack_chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16))
    # Odd-length dummy data chunk (5 bytes + 1 pad byte) to verify alignment handling.
    data_chunk = _pack_chunk(b"data", b"\x00\x01\x02\x03\x04")
    bext_chunk = _pack_chunk(
        b"bext",
        _build_bext_payload("BEXT heavy wooden door slam", "ProFoleyStudio"),
    )
    list_chunk = _pack_chunk(
        b"LIST",
        _build_list_info_payload(
            [
                (b"INAM", "Old Door Name"),
                (b"ICMT", "LIST comment fallback"),
                (b"IART", "List Artist"),
                (b"IPRD", "Sonniss GDC 2024"),
                (b"IKEY", "oak, hinge, latch"),
            ]
        ),
    )
    ixml_xml = (
        b"<BWFXML>"
        b"<PROJECT>FoleyFeature</PROJECT>"
        b"<USER>"
        b"<CATEGORY>DOORS</CATEGORY>"
        b"<SUBCATEGORY>Wood</SUBCATEGORY>"
        b"<CATID>DOORWood</CATID>"
        b"<FXNAME>Heavy Oak Door Slam</FXNAME>"
        b"<KEYWORDS>wooden, slam, echo</KEYWORDS>"
        b"<DESIGNER>Jane Foley</DESIGNER>"
        b"<MICROPHONE>Sennheiser MKH 8060</MICROPHONE>"
        b"</USER>"
        b"</BWFXML>\x00"
    )
    ixml_chunk = _pack_chunk(b"iXML", ixml_xml)

    body = fmt_chunk + data_chunk + list_chunk + bext_chunk + ixml_chunk
    wav_bytes = struct.pack("<4sI4s", b"RIFF", 4 + len(body), b"WAVE") + body
    wav_path = tmp_path / "DOORWood_FallbackName_CB_Pack01.wav"
    wav_path.write_bytes(wav_bytes)

    chunks = parse_wav_chunks(wav_path)
    assert set(chunks.keys()) == {"bext", "iXML", "LIST-INFO"}

    meta = extract_audio_metadata(wav_path)
    # Priority: iXML > bext > LIST-INFO > UCS filename.
    assert meta.ucs_category == "DOORS"
    assert meta.ucs_subcategory == "Wood"
    assert meta.cat_id == "DOORWood"
    assert meta.fx_name == "Heavy Oak Door Slam"  # iXML wins over LIST INAM.
    assert meta.description == "BEXT heavy wooden door slam"  # bext wins over LIST ICMT.
    assert meta.designer == "Jane Foley"  # iXML wins over LIST IART.
    assert meta.library == "Sonniss GDC 2024"  # Filled from LIST IPRD.
    assert meta.microphone == "Sennheiser MKH 8060"
    assert meta.time_reference == 48000
    assert "oak" in [k.lower() for k in meta.keywords]
    assert "wooden" in [k.lower() for k in meta.keywords]
    tokens = meta.search_tokens()
    assert "mkh" in tokens and "sonniss" in tokens and "doors" in tokens


def test_rf64_wav_with_ds64_chunk_size_override(tmp_path: Path) -> None:
    fmt_chunk = _pack_chunk(b"fmt ", struct.pack("<HHIIHH", 1, 2, 96000, 576000, 6, 24))
    data_payload = b"\x00" * 24
    # Declare data chunk size as 0xFFFFFFFF so parser must resolve via ds64.
    data_chunk = struct.pack("<4sI", b"data", 0xFFFFFFFF) + data_payload
    ixml_chunk = _pack_chunk(
        b"iXML",
        b"<BWFXML><CATEGORY>EXPLOSIONS</CATEGORY><CATID>EXPLDest</CATID><FXNAME>Blast</FXNAME></BWFXML>",
    )
    ds64_payload = struct.pack("<QQQI", 1024, len(data_payload), 4, 0)
    ds64_chunk = _pack_chunk(b"ds64", ds64_payload)

    body = ds64_chunk + fmt_chunk + data_chunk + ixml_chunk
    rf64_bytes = struct.pack("<4sI4s", b"RF64", 0xFFFFFFFF, b"WAVE") + body
    wav_path = tmp_path / "rf64_test.wav"
    wav_path.write_bytes(rf64_bytes)

    meta = extract_audio_metadata(wav_path)
    assert meta.ucs_category == "EXPLOSIONS"
    assert meta.cat_id == "EXPLDest"
    assert meta.fx_name == "Blast"


def test_ucs_v821_filename_and_esc50_fallback() -> None:
    parsed = parse_ucs_filename("FEETHmn_GravelRunFast_CB_SonnissGDC.wav")
    assert parsed["cat_id"] == "FEETHmn"
    assert parsed["ucs_category"] == "FOOTSTEPS"
    assert parsed["ucs_subcategory"] == "Hmn"
    assert parsed["fx_name"] == "GravelRunFast"
    assert parsed["designer"] == "CB"
    assert parsed["library"] == "SonnissGDC"
    assert "footsteps" in parsed["keywords"]

    esc = parse_ucs_filename("crackling_fire_1-7057-A-12.wav")
    assert esc["ucs_category"] == "FIRE"
