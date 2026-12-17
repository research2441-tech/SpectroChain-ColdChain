"""Off-chain mirror of the chaincode hash chain, Eq. (10):
H_i = SHA-256(D_i || H_{i-1}).

The same canonical JSON encoding is used by coldchain_chaincode.go, so a
record exported from the ledger can be re-verified here.
"""

import hashlib
import json

GENESIS = "0" * 64


def observation_record(shipment_id, seq, sensor_id, reading_time, est_temp_c, peak_nm,
                       thermal_class, urgency, compliant) -> dict:
    """Build D_i exactly as RecordObservation in coldchain_chaincode.go does."""
    return {
        "type": "observation", "shipmentId": str(shipment_id), "seq": str(seq),
        "sensorId": str(sensor_id), "readingTime": str(reading_time),
        "estTempC": f"{est_temp_c:.3f}", "peakNm": f"{peak_nm:.3f}",
        "thermalClass": thermal_class, "urgency": f"{urgency:.3f}",
        "compliant": "true" if compliant else "false",
    }


def canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


def link(record: dict, prev_hash: str) -> str:
    return hashlib.sha256(canonical(record) + prev_hash.encode()).hexdigest()


class HashChain:
    def __init__(self):
        self.records, self.hashes = [], []

    def append(self, record: dict) -> str:
        h = link(record, self.hashes[-1] if self.hashes else GENESIS)
        self.records.append(record)
        self.hashes.append(h)
        return h

    def verify(self):
        """Return (True, None) or (False, index of the first broken link)."""
        prev = GENESIS
        for i, (rec, h) in enumerate(zip(self.records, self.hashes)):
            if link(rec, prev) != h:
                return False, i
            prev = h
        return True, None
