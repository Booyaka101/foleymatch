"""Pure-Python RIFF/RF64 WAV metadata parser (bext, iXML, LIST-INFO) and UCS v8.2.1 decoder."""

from __future__ import annotations

import os
import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Official UCS v8.2.1 CatShort prefixes mapped to (Canonical Category, expansion tokens).
UCS_CATSHORT_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "AIR": ("AIR", ("air", "hiss", "pneumatic")),
    "ALRM": ("ALARMS", ("alarm", "siren", "alert")),
    "AMB": ("AMBIENCE", ("ambience", "atmosphere", "roomtone")),
    "AMBI": ("AMBIENCE", ("ambience", "atmosphere")),
    "ANML": ("ANIMALS", ("animal", "creature")),
    "ANIM": ("ANIMALS", ("animal",)),
    "ARCH": ("ARCHIVAL", ("archival", "vintage")),
    "BELL": ("BELLS", ("bell", "chime")),
    "BIRD": ("BIRDS", ("bird", "chirp")),
    "BOAT": ("BOATS", ("boat", "ship", "marine")),
    "BULL": ("BULLETS", ("bullet", "ricochet", "whiz")),
    "CART": ("CARTOON", ("cartoon", "comedy")),
    "CERM": ("CERAMICS", ("ceramic", "pottery")),
    "CHAN": ("CHAINS", ("chain", "metal")),
    "CLOK": ("CLOCKS", ("clock", "tick", "timepiece")),
    "CLTH": ("CLOTH", ("cloth", "fabric", "rustle")),
    "COMM": ("COMMUNICATIONS", ("communications", "radio", "phone")),
    "COMP": ("COMPUTERS", ("computer", "keyboard", "digital")),
    "CREA": ("CREATURES", ("creature", "monster")),
    "CRWD": ("CROWDS", ("crowd", "people", "walla")),
    "DESN": ("DESIGNED", ("designed", "cinematic")),
    "DEST": ("DESTRUCTION", ("destruction", "crash", "collapse")),
    "DIRT": ("DIRT & SAND", ("dirt", "sand", "gravel", "earth")),
    "DOOR": ("DOORS", ("door", "latch", "creak")),
    "DRAW": ("DRAWERS", ("drawer", "cabinet")),
    "ELEC": ("ELECTRICITY", ("electricity", "electric", "spark", "hum")),
    "EXPL": ("EXPLOSIONS", ("explosion", "blast", "boom")),
    "FART": ("FARTS", ("fart", "flatulence")),
    "FEET": ("FOOTSTEPS", ("footstep", "footsteps", "step", "walk")),
    "FIRE": ("FIRE", ("fire", "flame", "crackle", "burn")),
    "FOLEY": ("FOLEY", ("foley", "prop")),
    "FOLI": ("VEGETATION", ("foliage", "leaves", "brush", "vegetation")),
    "FOLY": ("FOLEY", ("foley", "prop")),
    "FOOD": ("FOOD & DRINK", ("food", "drink", "kitchen")),
    "FS": ("FOOTSTEPS", ("footstep", "footsteps")),
    "GAME": ("GAMES", ("game", "arcade")),
    "GLAS": ("GLASS", ("glass", "shatter", "clink")),
    "GORE": ("GORE", ("gore", "flesh", "squish")),
    "GUN": ("GUNS", ("gun", "gunshot", "weapon")),
    "GUNS": ("GUNS", ("gun", "gunshot", "weapon")),
    "HORN": ("HORNS", ("horn", "honk")),
    "HUM": ("HUMAN", ("human", "body")),
    "ICE": ("ICE", ("ice", "crack", "freeze")),
    "IMP": ("IMPACTS", ("impact", "hit", "thud")),
    "IMPT": ("IMPACTS", ("impact", "hit", "thud")),
    "LASE": ("LASERS", ("laser", "beam", "scifi")),
    "LEAT": ("LEATHER", ("leather", "creak")),
    "LIQD": ("LIQUID & MUD", ("liquid", "mud", "splash")),
    "MACH": ("MACHINES", ("machine", "mechanical", "motor")),
    "MAGI": ("MAGIC", ("magic", "spell", "shimmer")),
    "MECH": ("MECHANICAL", ("mechanical", "mechanism", "gear")),
    "METL": ("METAL", ("metal", "metallic", "clang")),
    "MOTO": ("MOTORS", ("motor", "engine")),
    "MOVM": ("MOVEMENT", ("movement", "motion", "rustle")),
    "MUSC": ("MUSICAL", ("musical", "instrument", "tone")),
    "NATU": ("NATURAL DISASTER", ("nature", "earthquake", "disaster")),
    "OBJ": ("OBJECTS", ("object", "prop")),
    "OFFC": ("OFFICE", ("office", "paper", "desk")),
    "PAPR": ("PAPER", ("paper", "page", "rustle")),
    "PLAS": ("PLASTIC", ("plastic", "synthetic")),
    "PLST": ("PLASTIC", ("plastic", "synthetic")),
    "RAIN": ("RAIN", ("rain", "weather", "downpour")),
    "ROBO": ("ROBOTS", ("robot", "servo", "mech")),
    "ROCK": ("ROCKS", ("rock", "stone", "gravel")),
    "ROPE": ("ROPE", ("rope", "creak")),
    "RUBR": ("RUBBER", ("rubber", "squeak")),
    "SCIF": ("SCI-FI", ("scifi", "futuristic", "synth")),
    "SNOW": ("SNOW", ("snow", "crunch")),
    "SPOR": ("SPORTS", ("sports", "ball")),
    "TOOL": ("TOOLS", ("tool", "hammer", "wrench")),
    "TOYS": ("TOYS", ("toy", "rattle")),
    "TRAF": ("TRAFFIC", ("traffic", "road", "car")),
    "TRAN": ("TRAINS", ("train", "rail", "locomotive")),
    "UI": ("USER INTERFACE", ("interface", "ui", "click", "beep")),
    "VEHC": ("VEHICLES", ("vehicle", "car", "engine")),
    "VOX": ("VOICES", ("voice", "vocal", "speech")),
    "WATR": ("WATER", ("water", "splash", "wave", "stream")),
    "WEAP": ("WEAPONS", ("weapon", "sword", "blade")),
    "WEAT": ("WEATHER", ("weather", "storm", "thunder")),
    "WHOO": ("WHOOSHES", ("whoosh", "swish", "passby")),
    "WHSH": ("WHOOSHES", ("whoosh", "swish", "passby")),
    "WIND": ("WIND", ("wind", "gust", "breeze")),
    "WING": ("WINGS", ("wing", "flap", "flutter")),
    "WOOD": ("WOOD", ("wood", "wooden", "creak", "knock")),
}

# Fallback keyword-to-UCS category mapping for non-UCS libraries (e.g. ESC-50 / folder packs).
_FALLBACK_CATEGORY_KEYWORDS: dict[str, str] = {
    "rain": "RAIN",
    "thunder": "WEATHER",
    "thunderstorm": "WEATHER",
    "wind": "WIND",
    "fire": "FIRE",
    "crackling": "FIRE",
    "flame": "FIRE",
    "campfire": "FIRE",
    "fireworks": "EXPLOSIONS",
    "explosion": "EXPLOSIONS",
    "footstep": "FOOTSTEPS",
    "footsteps": "FOOTSTEPS",
    "door": "DOORS",
    "glass": "GLASS",
    "water": "WATER",
    "waves": "WATER",
    "ocean": "WATER",
    "sea": "WATER",
    "pouring": "WATER",
    "splash": "WATER",
    "train": "TRAINS",
    "car": "VEHICLES",
    "engine": "VEHICLES",
    "airplane": "VEHICLES",
    "helicopter": "VEHICLES",
    "siren": "ALARMS",
    "alarm": "ALARMS",
    "clock": "CLOCKS",
    "bell": "BELLS",
    "bells": "BELLS",
    "keyboard": "COMPUTERS",
    "mouse": "COMPUTERS",
    "dog": "ANIMALS",
    "cat": "ANIMALS",
    "bird": "BIRDS",
    "rooster": "BIRDS",
    "crow": "BIRDS",
    "frog": "ANIMALS",
    "insects": "ANIMALS",
    "metal": "METAL",
    "wood": "WOOD",
    "cloth": "CLOTH",
    "whoosh": "WHOOSHES",
    "impact": "IMPACTS",
    "hit": "IMPACTS",
    "thud": "IMPACTS",
    "gun": "GUNS",
    "weapon": "WEAPONS",
    "crowd": "CROWDS",
    "laughing": "VOICES",
    "crying": "VOICES",
    "coughing": "VOICES",
    "clapping": "HUMAN",
    "breathing": "HUMAN",
    "chainsaw": "TOOLS",
    "saw": "TOOLS",
    "washing": "MACHINES",
    "vacuum": "MACHINES",
}

_CATID_PREFIX_RE = re.compile(r"^([A-Z]{2,5})([A-Z][a-zA-Z0-9]+)?$")
_KEYWORD_SPLIT_RE = re.compile(r"[,;|/]+")
_TOKEN_RE = re.compile(r"[_\-\s./\\()\[\],;:+]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

_MAX_META_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB safety guard for malformed metadata chunks.


@dataclass(slots=True)
class AudioMetadata:
    ucs_category: str | None = None
    ucs_subcategory: str | None = None
    cat_id: str | None = None
    fx_name: str | None = None
    description: str | None = None
    keywords: list[str] = field(default_factory=list)
    designer: str | None = None
    library: str | None = None
    microphone: str | None = None
    project: str | None = None
    originator: str | None = None
    origination_date: str | None = None
    time_reference: int | None = None
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable metadata dict (omitting empty None fields)."""
        out: dict[str, Any] = {}
        for attr in (
            "ucs_category",
            "ucs_subcategory",
            "cat_id",
            "fx_name",
            "description",
            "designer",
            "library",
            "microphone",
            "project",
            "originator",
            "origination_date",
            "time_reference",
        ):
            val = getattr(self, attr)
            if val is not None and val != "":
                out[attr] = val
        if self.keywords:
            out["keywords"] = list(self.keywords)
        if self.sources:
            out["sources"] = list(self.sources)
        return out

    def search_tokens(self) -> list[str]:
        """Collect normalized search tokens from BWF, iXML, LIST-INFO, and UCS fields."""
        fields: list[str] = []
        for attr in (
            "ucs_category",
            "ucs_subcategory",
            "cat_id",
            "fx_name",
            "description",
            "designer",
            "library",
            "microphone",
            "project",
        ):
            val = getattr(self, attr)
            if val:
                fields.append(str(val))
        fields.extend(self.keywords)

        seen: set[str] = set()
        tokens: list[str] = []
        for text in fields:
            expanded = _CAMEL_RE.sub(" ", text)
            for raw in _TOKEN_RE.split(expanded):
                tok = raw.strip().lower()
                if len(tok) >= 2 and tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
        return tokens


def _safe_open_path(path: str | Path) -> str:
    resolved = str(Path(path).resolve())
    if os.name == "nt" and len(resolved) >= 240 and not resolved.startswith("\\\\?\\"):
        if resolved.startswith("\\\\"):
            return "\\\\?\\UNC\\" + resolved.lstrip("\\")
        return "\\\\?\\" + resolved
    return resolved


def _decode_cstr(raw: bytes) -> str:
    """Decode a null-padded RIFF byte slice with UTF-8 -> Latin-1 fallback."""
    trimmed = raw.split(b"\x00", 1)[0].strip()
    if not trimmed:
        return ""
    try:
        return trimmed.decode("utf-8").strip()
    except UnicodeDecodeError:
        return trimmed.decode("latin-1", errors="replace").strip()


def _parse_keywords_str(raw: str) -> list[str]:
    if not raw:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in _KEYWORD_SPLIT_RE.split(raw):
        cleaned = part.strip()
        low = cleaned.lower()
        if cleaned and low not in seen:
            seen.add(low)
            items.append(cleaned)
    return items


def _parse_bext_chunk(payload: bytes) -> dict[str, Any]:
    """Parse EBU Tech 3285 Broadcast Wave Format (`bext`) chunk."""
    if len(payload) < 348:
        return {}
    out: dict[str, Any] = {}
    desc = _decode_cstr(payload[0:256])
    orig = _decode_cstr(payload[256:288])
    orig_ref = _decode_cstr(payload[288:320])
    orig_date = _decode_cstr(payload[320:330])
    orig_time = _decode_cstr(payload[330:338])
    time_ref = struct.unpack_from("<Q", payload, 338)[0]

    if desc:
        out["description"] = desc
    if orig:
        out["originator"] = orig
    if orig_ref:
        out["originator_reference"] = orig_ref
    if orig_date:
        out["origination_date"] = orig_date
    if orig_time:
        out["origination_time"] = orig_time
    if time_ref:
        out["time_reference"] = int(time_ref)
    if len(payload) > 602:
        coding = _decode_cstr(payload[602:])
        if coding:
            out["coding_history"] = coding
    return out


def _parse_ixml_chunk(payload: bytes) -> dict[str, Any]:
    """Parse iXML (`<BWFXML>`) chunk including Soundminer/UCS/USER subtrees."""
    cleaned = payload.replace(b"\x00", b"").strip()
    if not cleaned:
        return {}
    try:
        text = cleaned.decode("utf-8")
    except UnicodeDecodeError:
        text = cleaned.decode("latin-1", errors="replace")

    end_tag_idx = text.upper().rfind("</BWFXML>")
    if end_tag_idx != -1:
        text = text[: end_tag_idx + len("</BWFXML>")]
    start_idx = text.find("<")
    if start_idx > 0:
        text = text[start_idx:]

    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return {}

    tag_map: dict[str, str] = {}
    for elem in root.iter():
        if not elem.text or not elem.text.strip():
            continue
        local_tag = elem.tag.split("}")[-1].strip().upper()
        val = elem.text.strip()
        # Keep first occurrence or allow deeper USER/SOUNDMINER/UCS tags to fill missing fields.
        if local_tag not in tag_map:
            tag_map[local_tag] = val

    out: dict[str, Any] = {}
    if "CATEGORY" in tag_map:
        out["ucs_category"] = tag_map["CATEGORY"].upper()
    if "SUBCATEGORY" in tag_map:
        out["ucs_subcategory"] = tag_map["SUBCATEGORY"]
    if "CATID" in tag_map:
        out["cat_id"] = tag_map["CATID"]
    if "FXNAME" in tag_map:
        out["fx_name"] = tag_map["FXNAME"]
    if "DESCRIPTION" in tag_map:
        out["description"] = tag_map["DESCRIPTION"]
    elif "NOTE" in tag_map:
        out["description"] = tag_map["NOTE"]
    elif "NOTES" in tag_map:
        out["description"] = tag_map["NOTES"]
    if "KEYWORDS" in tag_map:
        out["keywords"] = _parse_keywords_str(tag_map["KEYWORDS"])
    if "DESIGNER" in tag_map:
        out["designer"] = tag_map["DESIGNER"]
    if "LIBRARY" in tag_map:
        out["library"] = tag_map["LIBRARY"]
    if "MICROPHONE" in tag_map:
        out["microphone"] = tag_map["MICROPHONE"]
    if "PROJECT" in tag_map:
        out["project"] = tag_map["PROJECT"]
    return out


def _parse_list_info_chunk(payload: bytes) -> dict[str, Any]:
    """Parse RIFF `LIST` -> `INFO` subchunks (`INAM`, `ICMT`, `IART`, `IPRD`, `IGNR`, `IKEY`)."""
    if len(payload) < 4 or payload[:4] != b"INFO":
        return {}
    out: dict[str, Any] = {}
    cursor = 4
    total = len(payload)
    while cursor + 8 <= total:
        sub_id, sub_size = struct.unpack_from("<4sI", payload, cursor)
        cursor += 8
        if cursor + sub_size > total:
            break
        val = _decode_cstr(payload[cursor : cursor + sub_size])
        cursor += sub_size + (sub_size & 1)
        if not val:
            continue
        key = sub_id.decode("ascii", errors="ignore").upper()
        if key == "INAM":
            out["fx_name"] = val
        elif key == "ICMT":
            out["description"] = val
        elif key == "IART":
            out["designer"] = val
        elif key == "IPRD":
            out["library"] = val
        elif key == "IGNR":
            out["ucs_category"] = val.upper()
        elif key == "IKEY":
            out["keywords"] = _parse_keywords_str(val)
        elif key == "ICRD":
            out["origination_date"] = val
    return out


def parse_wav_chunks(file_path: str | Path) -> dict[str, dict[str, Any]]:
    """Stream-parse RIFF/RF64 WAV metadata chunks without loading audio data into RAM."""
    safe = _safe_open_path(file_path)
    result: dict[str, dict[str, Any]] = {}
    try:
        file_size = os.path.getsize(safe)
        if file_size < 12:
            return result
        with open(safe, "rb") as fh:
            header = fh.read(12)
            if len(header) < 12:
                return result
            riff_id, _riff_size, form_type = struct.unpack("<4sI4s", header)
            if riff_id not in (b"RIFF", b"RF64") or form_type != b"WAVE":
                return result

            ds64_sizes: dict[bytes, int] = {}
            is_rf64 = riff_id == b"RF64"

            while True:
                ck_hdr = fh.read(8)
                if len(ck_hdr) < 8:
                    break
                ck_id, ck_size = struct.unpack("<4sI", ck_hdr)
                pos_after_hdr = fh.tell()

                # Resolve RF64 64-bit chunk size overrides.
                actual_size = int(ck_size)
                if is_rf64 and ck_size == 0xFFFFFFFF:
                    actual_size = ds64_sizes.get(ck_id, 0)
                    if actual_size <= 0:
                        break

                if pos_after_hdr + actual_size > file_size:
                    # Truncated trailing chunk: clamp for metadata, abort for audio data.
                    if ck_id.lower() in (b"bext", b"ixml", b"list"):
                        actual_size = max(0, file_size - pos_after_hdr)
                    else:
                        break

                ck_lower = ck_id.lower()
                if is_rf64 and ck_id == b"ds64" and actual_size >= 28:
                    raw_ds64 = fh.read(min(actual_size, _MAX_META_CHUNK_BYTES))
                    if len(raw_ds64) >= 28:
                        _r64, data64, _samp64, table_len = struct.unpack_from("<QQQI", raw_ds64, 0)
                        ds64_sizes[b"data"] = int(data64)
                        offset = 28
                        for _ in range(min(int(table_len), 1024)):
                            if offset + 12 > len(raw_ds64):
                                break
                            tid, tsize = struct.unpack_from("<4sQ", raw_ds64, offset)
                            ds64_sizes[tid] = int(tsize)
                            offset += 12
                elif ck_lower == b"bext" and actual_size <= _MAX_META_CHUNK_BYTES:
                    parsed = _parse_bext_chunk(fh.read(actual_size))
                    if parsed:
                        result["bext"] = parsed
                elif ck_lower == b"ixml" and actual_size <= _MAX_META_CHUNK_BYTES:
                    parsed = _parse_ixml_chunk(fh.read(actual_size))
                    if parsed:
                        result["iXML"] = parsed
                elif ck_lower == b"list" and actual_size <= _MAX_META_CHUNK_BYTES:
                    list_type = fh.read(4)
                    if list_type == b"INFO":
                        rest = fh.read(max(0, actual_size - 4))
                        parsed = _parse_list_info_chunk(list_type + rest)
                        if parsed:
                            result["LIST-INFO"] = parsed
                # Seek deterministically to next word-aligned chunk boundary.
                next_pos = pos_after_hdr + actual_size + (actual_size & 1)
                if next_pos <= pos_after_hdr or next_pos > file_size:
                    break
                fh.seek(next_pos, os.SEEK_SET)
    except OSError:
        return result
    return result


def parse_ucs_filename(filename: str) -> dict[str, Any]:
    """Parse UCS v8.2.1 filename (`CatID_FXName_CreatorID_SourceID.wav`) or infer category."""
    stem = Path(filename).stem
    parts = [p for p in stem.split("_") if p]
    out: dict[str, Any] = {}
    if not parts:
        return out

    # Strict UCS CatID match on token 0 (e.g. DOORWood, FEETHmn, EXPLDest, RAIN, IMPT).
    match = _CATID_PREFIX_RE.match(parts[0])
    if match:
        cat_short = match.group(1)
        subcat = match.group(2)
        if cat_short in UCS_CATSHORT_MAP:
            category, expansions = UCS_CATSHORT_MAP[cat_short]
            out["cat_id"] = parts[0]
            out["ucs_category"] = category
            if subcat:
                out["ucs_subcategory"] = subcat
            out["keywords"] = list(expansions)
            if len(parts) >= 2:
                out["fx_name"] = parts[1]
            if len(parts) >= 3:
                out["designer"] = parts[2]
            if len(parts) >= 4:
                out["library"] = parts[3]
            return out

    # Fallback inference for non-UCS naming (e.g. ESC-50 `crackling_fire_1-7057-A-12.wav`).
    expanded = _CAMEL_RE.sub(" ", stem)
    tokens = [t.lower() for t in _TOKEN_RE.split(expanded) if t]
    for tok in tokens:
        upper = tok.upper()
        if upper in UCS_CATSHORT_MAP:
            category, expansions = UCS_CATSHORT_MAP[upper]
            out["ucs_category"] = category
            out["cat_id"] = upper
            out["keywords"] = list(expansions)
            return out
        if tok in _FALLBACK_CATEGORY_KEYWORDS:
            out["ucs_category"] = _FALLBACK_CATEGORY_KEYWORDS[tok]
            return out
    return out


def extract_audio_metadata(
    file_path: str | Path,
    root_dir: str | Path | None = None,
) -> AudioMetadata:
    """Extract and priority-merge metadata: iXML > bext > LIST-INFO > UCS filename."""
    path = Path(file_path).resolve()
    chunks = parse_wav_chunks(path) if path.suffix.lower() in {".wav", ".bwf", ".rf64"} else {}
    ucs_parsed = parse_ucs_filename(path.name)

    # Also inspect parent folder name if filename yielded no UCS category.
    if "ucs_category" not in ucs_parsed and path.parent.name:
        parent_ucs = parse_ucs_filename(path.parent.name)
        if "ucs_category" in parent_ucs:
            ucs_parsed.setdefault("ucs_category", parent_ucs["ucs_category"])
            if "cat_id" in parent_ucs:
                ucs_parsed.setdefault("cat_id", parent_ucs["cat_id"])

    # Priority order: iXML > bext > LIST-INFO > UCS filename.
    layers: list[tuple[str, dict[str, Any]]] = []
    for src_name in ("iXML", "bext", "LIST-INFO"):
        if src_name in chunks:
            layers.append((src_name, chunks[src_name]))
    if ucs_parsed:
        layers.append(("UCS", ucs_parsed))

    meta = AudioMetadata()
    seen_kw: set[str] = set()

    for src_name, data in layers:
        meta.sources.append(src_name)
        for field_name in (
            "ucs_category",
            "ucs_subcategory",
            "cat_id",
            "fx_name",
            "description",
            "designer",
            "library",
            "microphone",
            "project",
            "originator",
            "origination_date",
            "time_reference",
        ):
            if getattr(meta, field_name) is None and data.get(field_name) is not None:
                setattr(meta, field_name, data[field_name])

        for kw in data.get("keywords", []):
            low = str(kw).strip().lower()
            if low and low not in seen_kw:
                seen_kw.add(low)
                meta.keywords.append(str(kw).strip())

    # If iXML/bext supplied a CATID without CATEGORY, map its UCS prefix automatically.
    if meta.cat_id and not meta.ucs_category:
        m = _CATID_PREFIX_RE.match(meta.cat_id)
        if m and m.group(1) in UCS_CATSHORT_MAP:
            meta.ucs_category = UCS_CATSHORT_MAP[m.group(1)][0]

    # Normalize category to uppercase.
    if meta.ucs_category:
        meta.ucs_category = meta.ucs_category.strip().upper()

    return meta
