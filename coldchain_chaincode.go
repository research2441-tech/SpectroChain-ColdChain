// Hyperledger Fabric chaincode for spectroscopy-based cold-chain compliance.
//
// Functions
//
//	RegisterShipment       register a shipment with its permitted temperature window
//	RecordObservation      store an optical reading, check compliance, extend the hash chain
//	RecordCorrectiveAction inspection / quarantine / release, also hash-chained
//	GetShipment, GetHistory, VerifyChain
//
// Hash chain, Eq. (10) of the manuscript: H_i = SHA-256(D_i || H_{i-1}), where D_i is
// the canonical JSON of the record (sorted keys, no spaces, every value a string with
// fixed decimals). hash_chain.py builds the identical encoding for off-chain checks.
//
// Values must be ASCII and must not contain '<', '>' or '&' (Go's JSON encoder escapes them).
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/hyperledger/fabric-contract-api-go/v2/contractapi"
)

const genesisHash = "0000000000000000000000000000000000000000000000000000000000000000"

// ColdChainContract implements the smart contract.
type ColdChainContract struct {
	contractapi.Contract
}

// Shipment is the world-state entry for one shipment.
type Shipment struct {
	ShipmentID string  `json:"shipmentId"`
	Product    string  `json:"product"`
	MinTempC   float64 `json:"minTempC"`
	MaxTempC   float64 `json:"maxTempC"`
	Status     string  `json:"status"` // IN_TRANSIT, ALERT, QUARANTINED, RELEASED
	Seq        int     `json:"seq"`    // number of chained records
	LastHash   string  `json:"lastHash"`
}

// ChainedRecord is one observation or corrective action with its hash link.
type ChainedRecord struct {
	Data     map[string]string `json:"data"`
	PrevHash string            `json:"prevHash"`
	Hash     string            `json:"hash"`
}

func f3(x float64) string { return strconv.FormatFloat(x, 'f', 3, 64) }

func linkHash(data map[string]string, prev string) (string, error) {
	canon, err := json.Marshal(data) // map keys are emitted in sorted order
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(append(canon, []byte(prev)...))
	return hex.EncodeToString(sum[:]), nil
}

func (c *ColdChainContract) getShipment(ctx contractapi.TransactionContextInterface, id string) (*Shipment, error) {
	raw, err := ctx.GetStub().GetState("SHIP_" + id)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, fmt.Errorf("shipment %s is not registered", id)
	}
	var s Shipment
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

func (c *ColdChainContract) putShipment(ctx contractapi.TransactionContextInterface, s *Shipment) error {
	raw, err := json.Marshal(s)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState("SHIP_"+s.ShipmentID, raw)
}

func (c *ColdChainContract) appendRecord(ctx contractapi.TransactionContextInterface, s *Shipment, data map[string]string) (string, error) {
	data["shipmentId"] = s.ShipmentID
	data["seq"] = strconv.Itoa(s.Seq + 1)
	h, err := linkHash(data, s.LastHash)
	if err != nil {
		return "", err
	}
	key, err := ctx.GetStub().CreateCompositeKey("REC", []string{s.ShipmentID, fmt.Sprintf("%08d", s.Seq+1)})
	if err != nil {
		return "", err
	}
	raw, err := json.Marshal(ChainedRecord{Data: data, PrevHash: s.LastHash, Hash: h})
	if err != nil {
		return "", err
	}
	if err := ctx.GetStub().PutState(key, raw); err != nil {
		return "", err
	}
	s.Seq++
	s.LastHash = h
	return h, c.putShipment(ctx, s)
}

// RegisterShipment creates a shipment with its permitted temperature window.
func (c *ColdChainContract) RegisterShipment(ctx contractapi.TransactionContextInterface,
	shipmentID string, product string, minTempC float64, maxTempC float64) error {
	existing, err := ctx.GetStub().GetState("SHIP_" + shipmentID)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("shipment %s already exists", shipmentID)
	}
	if minTempC >= maxTempC {
		return fmt.Errorf("invalid temperature window [%v, %v]", minTempC, maxTempC)
	}
	return c.putShipment(ctx, &Shipment{ShipmentID: shipmentID, Product: product, MinTempC: minTempC,
		MaxTempC: maxTempC, Status: "IN_TRANSIT", Seq: 0, LastHash: genesisHash})
}

// RecordObservation stores one optical reading and checks product-specific compliance.
// thermalClass is the classifier output: normal, warning or critical.
func (c *ColdChainContract) RecordObservation(ctx contractapi.TransactionContextInterface,
	shipmentID string, sensorID string, readingTime string, estTempC float64, peakNm float64,
	thermalClass string, urgency float64) (string, error) {
	if thermalClass != "normal" && thermalClass != "warning" && thermalClass != "critical" {
		return "", fmt.Errorf("unknown thermal class %q", thermalClass)
	}
	s, err := c.getShipment(ctx, shipmentID)
	if err != nil {
		return "", err
	}
	if s.Status == "QUARANTINED" || s.Status == "RELEASED" {
		return "", fmt.Errorf("shipment %s is %s; no further observations accepted", shipmentID, s.Status)
	}
	compliant := estTempC >= s.MinTempC && estTempC <= s.MaxTempC && thermalClass != "critical"
	data := map[string]string{
		"type":         "observation",
		"sensorId":     sensorID,
		"readingTime":  readingTime,
		"estTempC":     f3(estTempC),
		"peakNm":       f3(peakNm),
		"thermalClass": thermalClass,
		"urgency":      f3(urgency),
		"compliant":    strconv.FormatBool(compliant),
	}
	if !compliant || thermalClass == "warning" {
		if thermalClass == "critical" || !compliant {
			s.Status = "ALERT"
		}
		payload, _ := json.Marshal(data)
		if err := ctx.GetStub().SetEvent("ThermalAlert", payload); err != nil {
			return "", err
		}
	}
	return c.appendRecord(ctx, s, data)
}

// RecordCorrectiveAction documents INSPECTION, QUARANTINE or RELEASE for a shipment.
func (c *ColdChainContract) RecordCorrectiveAction(ctx contractapi.TransactionContextInterface,
	shipmentID string, action string, actor string, note string) (string, error) {
	s, err := c.getShipment(ctx, shipmentID)
	if err != nil {
		return "", err
	}
	switch action {
	case "INSPECTION":
	case "QUARANTINE":
		s.Status = "QUARANTINED"
	case "RELEASE":
		if s.Status == "RELEASED" {
			return "", fmt.Errorf("shipment %s is already released", shipmentID)
		}
		s.Status = "RELEASED"
	default:
		return "", fmt.Errorf("unknown action %q", action)
	}
	ts, err := ctx.GetStub().GetTxTimestamp()
	if err != nil {
		return "", err
	}
	data := map[string]string{
		"type":   "corrective_action",
		"action": action,
		"actor":  actor,
		"note":   note,
		"txTime": strconv.FormatInt(ts.AsTime().Unix(), 10),
	}
	return c.appendRecord(ctx, s, data)
}

// GetShipment returns the current world state of a shipment.
func (c *ColdChainContract) GetShipment(ctx contractapi.TransactionContextInterface, shipmentID string) (*Shipment, error) {
	return c.getShipment(ctx, shipmentID)
}

// GetHistory returns every chained record of a shipment in order.
func (c *ColdChainContract) GetHistory(ctx contractapi.TransactionContextInterface, shipmentID string) ([]*ChainedRecord, error) {
	it, err := ctx.GetStub().GetStateByPartialCompositeKey("REC", []string{shipmentID})
	if err != nil {
		return nil, err
	}
	defer it.Close()
	var out []*ChainedRecord
	for it.HasNext() {
		kv, err := it.Next()
		if err != nil {
			return nil, err
		}
		var r ChainedRecord
		if err := json.Unmarshal(kv.Value, &r); err != nil {
			return nil, err
		}
		out = append(out, &r)
	}
	return out, nil
}

// VerifyChain recomputes every hash link; it returns the 1-based index of the first
// broken record, or 0 when the chain is intact.
func (c *ColdChainContract) VerifyChain(ctx contractapi.TransactionContextInterface, shipmentID string) (int, error) {
	recs, err := c.GetHistory(ctx, shipmentID)
	if err != nil {
		return -1, err
	}
	prev := genesisHash
	for i, r := range recs {
		h, err := linkHash(r.Data, prev)
		if err != nil {
			return -1, err
		}
		if h != r.Hash || r.PrevHash != prev {
			return i + 1, nil
		}
		prev = h
	}
	return 0, nil
}

func main() {
	cc, err := contractapi.NewChaincode(&ColdChainContract{})
	if err != nil {
		panic(fmt.Sprintf("error creating chaincode: %v", err))
	}
	if err := cc.Start(); err != nil {
		panic(fmt.Sprintf("error starting chaincode: %v", err))
	}
}
