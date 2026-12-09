"""Deterministic hardware QA benchmark builder grounded in unified_graph.json."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GRAPH_PATH = Path("data/graphs/unified_graph.json")
DEFAULT_OUTPUT_PATH = Path("data/eval/benchmark_qa.json")

VALID_CATEGORIES = ("single_hop", "multi_hop", "unanswerable")


@dataclass(frozen=True)
class EvidenceQuery:
    """Criteria for deterministically resolving a verbatim evidence string from the graph."""

    doc_id: str
    contains: str
    source: str | None = None
    target: str | None = None
    predicate: str | None = None


@dataclass(frozen=True)
class BenchmarkSpec:
    """Specification for a single benchmark QA item."""

    user_input: str
    reference: str
    category: str
    evidence_queries: tuple[EvidenceQuery, ...] = ()


BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = (
    # --- 5 Single-Doc Factual (single_hop) ---
    BenchmarkSpec(
        category="single_hop",
        user_input=(
            "Which GPIO pins on the ESP32-S3 are designated as strapping pins, "
            "and what are the default drive strengths for GPIO17 through GPIO20?"
        ),
        reference=(
            "On the ESP32-S3, GPIO0, GPIO3, GPIO45, and GPIO46 are strapping pins. "
            "The default drive strengths are 10 mA for GPIO17 and GPIO18, and 40 mA for GPIO19 and GPIO20."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="ESP32_S3",
                target="GPIO45",
                contains="GPIO0, GPIO3, GPIO45, GPIO46 : Strapping pins",
            ),
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="GPIO18",
                target="10_MA",
                contains="GPIO17 and GPIO18: 10 mA - GPIO19 and GPIO20: 40 mA",
            ),
        ),
    ),
    BenchmarkSpec(
        category="single_hop",
        user_input=(
            "What are the ESP32-S3 ESD ratings for Human Body Model (HBM) and Charged Device Model (CDM), "
            "and what is its typical high-level source current (IOH) at VDD = 3.3 V with VOH >= 2.64 V?"
        ),
        reference=(
            "The ESP32-S3 ESD ratings are ±2000 V for HBM (JS-001) and ±1000 V for CDM (JS-002). "
            "At VDD = 3.3 V, VOH >= 2.64 V, and PAD_DRIVER = 3, the typical high-level source current (IOH) is 40 mA."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="ESP32_S3",
                target="2000_V",
                contains="HBM (Human Body Mode) 1 ± 2000 V",
            ),
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="ESP32_S3",
                target="1000_V",
                contains="CDM (Charge Device Mode) 2 ± 1000 V",
            ),
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="ESP32_S3",
                target="2_64_V",
                contains="High-level source current (VDD 1 = 3.3 V, VOH >= 2.64 V, PAD_DRIVER = 3). IOH, Min = -. IOH, Typ = 40",
            ),
        ),
    ),
    BenchmarkSpec(
        category="single_hop",
        user_input=(
            "What are the main supply voltage (VDD) and digital interface voltage (VDDIO) "
            "operating ranges of the BME280 sensor?"
        ),
        reference=(
            "The BME280 main supply voltage (VDD) range is 1.71 V to 3.6 V, "
            "and the digital interface voltage (VDDIO) range is 1.2 V to 3.6 V."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="SPI",
                target="1_71_V",
                contains="VDD main supply voltage range: 1.71 V to 3.6 V",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="SPI",
                target="1_2_V",
                contains="VDDIO interface voltage range: 1.2 V to 3.6 V",
            ),
        ),
    ),
    BenchmarkSpec(
        category="single_hop",
        user_input=(
            "How is the BME280 SPI register address encoded in a control byte, "
            "and what is the ADC output resolution of its humidity measurement?"
        ),
        reference=(
            "In BME280 SPI communication, the control byte consists of the SPI register address, "
            "which is the full register address without bit 7. "
            "The humidity measurement resolution is fixed at 16-bit ADC output."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                contains="SPI register address (= full register address without bit 7)",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="BME280_SENSOR",
                target="ADC",
                contains="resolution of the humidity measurement is fixed at 16 bit ADC output.",
            ),
        ),
    ),
    BenchmarkSpec(
        category="single_hop",
        user_input=(
            "What configuration bit distinguishes normal mode from extended mode on the TMP102, "
            "what is its on-chip ADC resolution, and what is its supply voltage range?"
        ),
        reference=(
            "The TMP102 uses the EM bit (EM bit = 0 for normal mode, EM bit = 1 for extended mode) "
            "to distinguish between the two temperature register formats. Its on-chip 12-bit ADC offers "
            "resolutions down to 0.0625°C, and its supply voltage range is 1.4 V to 3.6 V."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                contains="mal mode (EM bit = 0) or extended mode (EM bit = 1)",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="ADC",
                contains="12-bit ADC offers resolutions down to 0.0625°C",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="1_4_V",
                contains="Supply voltage, 1.4 V to 3.6 V",
            ),
        ),
    ),
    # --- 7 Cross-Document Multi-Hop (multi_hop) ---
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "Can a 3.3 V rail in an ESP32-S3 system directly supply both the BME280 and TMP102 "
            "sensors within their specified voltage tolerances?"
        ),
        reference=(
            "Yes. The ESP32-S3 uses 3.3 V DC characteristics (and defaults VDD_SPI to 3.3 V). "
            "The BME280 supports VDD from 1.71 V to 3.6 V and VDDIO from 1.2 V to 3.6 V, "
            "while the TMP102 operates from 1.4 V to 3.6 V and is optimized for a 3.3 V supply."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="CAN",
                target="3_3_V",
                contains="(Default) 3.3 V supplied by VDD3P3_RTC",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="SPI",
                target="1_71_V",
                contains="VDD main supply voltage range: 1.71 V to 3.6 V",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="SPI",
                target="1_2_V",
                contains="VDDIO interface voltage range: 1.2 V to 3.6 V",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="CAN",
                target="3_6_V",
                contains="power supply in the range of 1.4 to 3.6 V. The device is optimized for operation at 3.3-V supply",
            ),
        ),
    ),
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "If an ESP32-S3R16V configures VDD_SPI to 1.8 V (making GPIO47 and GPIO48 operate at 1.8 V), "
            "are the BME280 VDDIO interface and TMP102 supply voltage ranges compatible with 1.8 V?"
        ),
        reference=(
            "Yes. On the ESP32-S3R16V, setting VDD_SPI to 1.8 V puts GPIO47 and GPIO48 at 1.8 V. "
            "This is compatible with the BME280 VDDIO interface range (1.2 V to 3.6 V) and VDD range (1.71 V to 3.6 V), "
            "as well as the TMP102 supply range (1.4 V to 3.6 V)."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="GPIO47",
                target="1_8_V",
                contains="working voltage for pins SPICLK_N and SPICLK_P (GPI",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="SPI",
                target="1_2_V",
                contains="VDDIO interface voltage range: 1.2 V to 3.6 V",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="1_4_V",
                contains="Supply voltage, 1.4 V to 3.6 V",
            ),
        ),
    ),
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "Compare the I2C bus interface support and maximum I2C clock frequencies across the "
            "ESP32-S3, BME280, and TMP102."
        ),
        reference=(
            "The ESP32-S3 provides two I2C bus interfaces usable in master or slave mode. "
            "The BME280 supports an I2C digital interface up to 3.4 MHz, "
            "while the TMP102 supports an I2C/SMBus two-wire interface in fast mode (1 kHz to 400 kHz) "
            "and high-speed mode up to 2.85 MHz."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="ESP32_S3",
                target="I2C",
                contains="ESP32-S3 has two I2C bus interfaces which are used for I2C master mode or slav",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="BME280_SENSOR",
                target="SPI",
                contains="Digital interface I²C (up to 3.4 MHz)",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="2_85_MHZ",
                contains="fast (1 kHz to 400 kHz) and high-speed (1 kHz to 2.85 MHz) modes",
            ),
        ),
    ),
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "Between the BME280 and TMP102, which sensor can interface with the ESP32-S3's SPI2 "
            "general-purpose SPI controller, and how do their SPI clock limits compare?"
        ),
        reference=(
            "Only the BME280 supports SPI (3- and 4-wire, up to 10 MHz); the TMP102 only supports "
            "I2C/SMBus two-wire communication. The ESP32-S3 SPI2 controller supports up to 80 MHz in "
            "1-line full-duplex (and up to 60 MHz in 4-line full-duplex), so the ESP32-S3 SPI2 clock "
            "must be configured at or below 10 MHz when communicating with the BME280."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="SPI",
                target="60_MHZ",
                contains="full-duplex communication with clock frequency up to 60 MHz",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="BME280_SENSOR",
                target="SPI",
                contains="SPI (3 and 4 wire, up to 10 MHz)",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="3_6V",
                contains="Digital output: SMBus, two-wire",
            ),
        ),
    ),
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "How do the I2C output low-level sink current (IOL) specifications of the BME280 and TMP102 "
            "compare with the ESP32-S3's GPIO low-level sink current capability at 3.3 V?"
        ),
        reference=(
            "Both the BME280 (Vol_SDI at IOL = 3 mA) and TMP102 (VOL for SDA and ALERT at IOL = 3 mA, "
            "with pull-up current limited to 3 mA max) specify 3 mA I2C sink current. "
            "The ESP32-S3 GPIO low-level sink current at VDD = 3.3 V (VOL = 0.495 V, PAD_DRIVER = 3) "
            "is typically 28 mA, which comfortably exceeds the 3 mA sensor bus requirement."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="BME280_SENSOR",
                target="3_MA",
                contains="Output low level I 2 C, Condition = VDDIO=1.62 V, Iol=3 mA",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="3_MA",
                contains="VOL Output logic SDA V+ > 2 V, IOL = 3 mA",
            ),
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                source="ESP32_S3",
                target="0_495_V",
                contains="Low-level sink current (VDD 1 = 3.3 V, VOL = 0.495 V, PAD_DRIVER = 3). IOL, Min = -. IOL, Typ = 28",
            ),
        ),
    ),
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "How do the ADC capabilities of the ESP32-S3 compare with the internal ADCs "
            "integrated in the BME280 and TMP102?"
        ),
        reference=(
            "The ESP32-S3 provides general-purpose ADC peripherals (including DMA-capable ADC access), "
            "whereas the BME280 uses an internal ADC with humidity resolution fixed at 16-bit ADC output "
            "and the TMP102 uses an on-chip 12-bit ADC with temperature resolution down to 0.0625°C."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                contains="peripherals on ESP32-S3 with DMA feature are SPI2, SPI3, UHCI0, I2S0, I2S1, LCD/CAM, AES, SHA, ADC, and RMT",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="BME280_SENSOR",
                target="ADC",
                contains="resolution of the humidity measurement is fixed at 16 bit ADC output.",
            ),
            EvidenceQuery(
                doc_id="tmp102_temp_sensor_datasheet",
                source="TMP102_TEMP_SENSOR",
                target="ADC",
                contains="on-chip 12-bit ADC offers resolutions down to 0.0625°C",
            ),
        ),
    ),
    BenchmarkSpec(
        category="multi_hop",
        user_input=(
            "Why should a designer avoid connecting a BME280 SPI sensor to ESP32-S3 pins GPIO26–GPIO32, "
            "and which ESP32-S3 SPI controller should be used instead?"
        ),
        reference=(
            "On the ESP32-S3, GPIO26 through GPIO32 are used by the SPI0/1 interface connected to "
            "in-package flash and PSRAM. For an external SPI peripheral like the BME280 (up to 10 MHz), "
            "the designer should use the general-purpose SPI2 controller, whose signals can be mapped "
            "to other GPIO pins via the GPIO matrix."
        ),
        evidence_queries=(
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                contains="GPIO26, GPIO27, GPIO28, GPIO29, GPIO30, GPIO31, GPIO32 : SPI0/1 interface connected to",
            ),
            EvidenceQuery(
                doc_id="esp32_s3_datasheet",
                contains="SPI2 is a general purpose SPI controller with access to a DMA channel",
            ),
            EvidenceQuery(
                doc_id="bme280_sensor_datasheet",
                source="BME280_SENSOR",
                target="SPI",
                contains="SPI (3 and 4 wire, up to 10 MHz)",
            ),
        ),
    ),
    # --- 3 Negative / Out-of-Scope (unanswerable) ---
    BenchmarkSpec(
        category="unanswerable",
        user_input="What is the maximum CAN FD data-phase bit rate (in Mbps) supported by the ESP32-S3?",
        reference=(
            "The provided datasheets do not specify a CAN FD data-phase bit rate for the ESP32-S3. "
            "This specification is absent from the available context."
        ),
    ),
    BenchmarkSpec(
        category="unanswerable",
        user_input="What is the BME280's built-in VOC gas sensor heater power consumption in milliwatts?",
        reference=(
            "The provided BME280 datasheet does not include a VOC gas sensor or heater power consumption "
            "specification. This specification is absent from the available context."
        ),
    ),
    BenchmarkSpec(
        category="unanswerable",
        user_input=(
            "What are the TMP102's SPI clock polarity (CPOL) and clock phase (CPHA) timing "
            "requirements when running at 20 MHz?"
        ),
        reference=(
            "The TMP102 does not support an SPI interface (it uses an I2C/SMBus two-wire interface "
            "up to 2.85 MHz), and no 20 MHz SPI CPOL/CPHA timing specification exists in the provided datasheets."
        ),
    ),
)


def _resolve_evidence(edges: list[dict[str, Any]], query: EvidenceQuery) -> str:
    """Find the first deterministic matching verbatim evidence string in graph edges."""
    for edge in edges:
        if edge.get("doc_id") != query.doc_id:
            continue
        if query.source is not None and edge.get("source") != query.source:
            continue
        if query.target is not None and edge.get("target") != query.target:
            continue
        if query.predicate is not None and edge.get("predicate") != query.predicate:
            continue
        evidence = edge.get("evidence", "")
        if query.contains in evidence:
            return evidence
    raise ValueError(f"Could not find matching evidence in graph for query: {query}")


def build_benchmark_dataset(graph_path: Path = DEFAULT_GRAPH_PATH) -> list[dict[str, Any]]:
    """Build the 15-question hardware evaluation benchmark grounded in unified_graph.json."""
    if not graph_path.exists():
        raise FileNotFoundError(f"Knowledge graph not found: {graph_path}")

    with graph_path.open("r", encoding="utf-8") as f:
        graph_data = json.load(f)

    edges: list[dict[str, Any]] = graph_data.get("edges", [])
    if not edges:
        raise ValueError(f"No edges found in graph: {graph_path}")

    dataset: list[dict[str, Any]] = []
    for spec in BENCHMARK_SPECS:
        if spec.category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category: {spec.category}")

        contexts: list[str] = []
        seen_contexts: set[str] = set()
        for query in spec.evidence_queries:
            evidence = _resolve_evidence(edges, query)
            if evidence not in seen_contexts:
                seen_contexts.add(evidence)
                contexts.append(evidence)

        dataset.append(
            {
                "user_input": spec.user_input,
                "reference": spec.reference,
                "reference_contexts": contexts,
                "category": spec.category,
            }
        )

    return dataset


def save_benchmark_dataset(
    dataset: list[dict[str, Any]],
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Persist the benchmark dataset as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return output_path


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for generating data/eval/benchmark_qa.json."""
    parser = argparse.ArgumentParser(
        description="Build deterministic 15-question hardware QA benchmark from unified_graph.json."
    )
    parser.add_argument(
        "--graph-path",
        type=Path,
        default=DEFAULT_GRAPH_PATH,
        help="Path to unified_graph.json (default: data/graphs/unified_graph.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for benchmark JSON (default: data/eval/benchmark_qa.json)",
    )
    args = parser.parse_args(argv)

    dataset = build_benchmark_dataset(graph_path=args.graph_path)
    out = save_benchmark_dataset(dataset, output_path=args.output)

    counts: dict[str, int] = {}
    for item in dataset:
        cat = item["category"]
        counts[cat] = counts.get(cat, 0) + 1

    print(f"Saved {len(dataset)} benchmark items to {out} ({counts})")


if __name__ == "__main__":
    main()
