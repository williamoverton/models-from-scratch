from decimal import Decimal

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        yield {"size": str(rng.randint(1, 100)), "source": rng.choice(("MiB", "GiB"))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(size, source):
    return str(int(size) * {"MiB": 1024, "GiB": 1024 * 1024}[source])


def cases_format_binary_size_label(rng, count):
    for _ in range(count):
        amount = rng.choice(
            (str(rng.randint(1, 512)), f"{rng.randint(1, 64)}.{rng.randint(0, 99):02d}")
        )
        yield {"amount": amount, "unit": rng.choice(("KiB", "MiB", "GiB", "TiB"))}


def resolve_format_binary_size_label(amount, unit):
    return f"{amount} {unit}"


def cases_convert_decimal_storage_units(rng, count):
    for _ in range(count):
        source, target = rng.sample(("MB", "kB"), 2)
        yield {
            "amount": str(rng.randint(1, 9999)),
            "source_unit": source,
            "target_unit": target,
        }


def resolve_convert_decimal_storage_units(amount, source_unit, target_unit):
    scale = {"MB": 1000, "kB": 1}
    return (
        f"{Decimal(amount) * scale[source_unit] / scale[target_unit]:f} {target_unit}"
    )


def cases_estimate_storage_blocks(rng, count):
    for _ in range(count):
        block = rng.choice((512, 1024, 4096, 8192))
        size = block * rng.randint(1, 128) - rng.choice((0, rng.randrange(block)))
        yield {"bytes": str(size), "block_bytes": str(block)}


def resolve_estimate_storage_blocks(bytes, block_bytes):
    block = int(block_bytes)
    return str((int(bytes) + block - 1) // block)


def cases_measure_archive_savings(rng, count):
    for _ in range(count):
        original = rng.randint(10, 2000)
        yield {
            "original_size": str(original),
            "compressed_size": str(rng.randint(1, original)),
        }


def resolve_measure_archive_savings(original_size, compressed_size):
    original = Decimal(original_size)
    return f"{(original - Decimal(compressed_size)) * 100 / original:.2f}%"


SCHEMA = Schema(
    id="files_size_conversion",
    tools=(
        Tool(
            id="files_size_conversion",
            names=(
                "convert_size_to_kib",
                "size_in_kibibytes",
                "convert_binary_size_to_kib",
                "calculate_size_in_kib",
                "mib_or_gib_to_kib",
                "express_size_in_kib",
                "compute_kibibytes",
                "convert_to_kibibytes",
                "get_binary_size_in_kib",
                "calculate_kib_from_binary_unit",
            ),
            descriptions=(
                "Convert a binary file size to KiB.",
                "Express a MiB or GiB size in KiB.",
                "Convert an amount in MiB or GiB to kibibytes using factors of 1024.",
                "Calculate KiB from a size in MiB or GiB.",
                "Return the kibibyte equivalent of the supplied binary size.",
                "Multiply a MiB or GiB amount by the appropriate binary factor to obtain KiB.",
                "Express a file size given in MiB or GiB as KiB.",
                "Compute the number of KiB in a binary size.",
                "Translate the supplied MiB or GiB amount into kibibytes.",
                "Convert the input size and source unit to KiB using binary units.",
            ),
            parameters=(
                Parameter(names=("size", "amount")),
                Parameter(names=("source", "source_unit")),
            ),
        ),
        Tool(
            id="convert_decimal_storage_units",
            names=("convert_decimal_storage_units",),
            descriptions=("Convert between decimal MB and kB using powers of 1000.",),
            parameters=(
                Parameter(("amount",)),
                Parameter(("source_unit",)),
                Parameter(("target_unit",)),
            ),
        ),
        Tool(
            id="format_binary_size_label",
            names=("format_binary_size_label",),
            descriptions=(
                "Attach a binary storage unit label without changing the numeric amount.",
            ),
            parameters=(
                Parameter(("amount",)),
                Parameter(("unit",)),
            ),
        ),
        Tool(
            id="estimate_storage_blocks",
            names=("estimate_storage_blocks",),
            descriptions=("Count whole allocation blocks from a byte count.",),
            parameters=(
                Parameter(("bytes",)),
                Parameter(("block_bytes",)),
            ),
        ),
        Tool(
            id="measure_archive_savings",
            names=("measure_archive_savings",),
            descriptions=("Report the percentage saved by compressing a file.",),
            parameters=(
                Parameter(("original_size",)),
                Parameter(("compressed_size",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="convert",
            traces=(
                (
                    User(
                        (
                            "Convert {size} {source} to KiB; 1 MiB = 1024 KiB and 1 GiB = 1024 MiB.",
                            "How many KiB are in {size} {source}? Use 1024 KiB per MiB and 1024 MiB per GiB.",
                            "Express {size} {source} in KiB, using 1024 KiB per MiB and 1024 MiB per GiB.",
                            "Calculate KiB for {size} {source}; take 1 MiB as 1024 KiB and 1 GiB as 1024 MiB.",
                            "What is {size} {source} in kibibytes? Use the binary factors 1024 KiB per MiB and 1024 MiB per GiB.",
                            "Convert the binary size {size} {source} into KiB, with 1 GiB = 1024 MiB and 1 MiB = 1024 KiB.",
                            "Find the KiB equivalent of {size} {source}; use 1024 MiB per GiB and 1024 KiB per MiB.",
                            "Translate {size} {source} to KiB. Each MiB has 1024 KiB and each GiB has 1024 MiB.",
                            "Give {size} {source} in KiB using 1024 KiB = 1 MiB and 1024 MiB = 1 GiB.",
                            "How many kibibytes equal {size} {source} if a MiB is 1024 KiB and a GiB is 1024 MiB?",
                            "Calculate the binary conversion of {size} {source} to KiB, using 1024 for both KiB per MiB and MiB per GiB.",
                            "Determine the KiB count for {size} {source}, with 1024 KiB in a MiB and 1024 MiB in a GiB.",
                        )
                    ),
                    Call("files_size_conversion"),
                    Assistant(("{result} KiB.", "{result} KiB.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="format_binary_size_label",
            traces=(
                (
                    User(
                        (
                            "Make a size label for {amount} in {unit}. Keep the number exactly as written.",
                            "Put the {unit} suffix after {amount} without converting or rounding it.",
                        )
                    ),
                    Call("format_binary_size_label"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_format_binary_size_label,
        ),
        Task(
            id="convert_decimal_storage_units",
            traces=(
                (
                    User(
                        (
                            "Express {amount} {source_unit} in {target_unit} using decimal units (1 MB = 1000 kB).",
                            "Using 1000 kB per MB, what is the {target_unit} equivalent of {amount} {source_unit}?",
                        )
                    ),
                    Call("convert_decimal_storage_units"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_convert_decimal_storage_units,
        ),
        Task(
            id="estimate_storage_blocks",
            traces=(
                (
                    User(
                        (
                            "How many whole {block_bytes}-byte allocation blocks are needed for a {bytes}-byte file, including any partially occupied block?",
                            "A {bytes}-byte file is stored in blocks of {block_bytes} bytes. Count all blocks it would occupy.",
                        )
                    ),
                    Call("estimate_storage_blocks"),
                    Assistant(("Blocks needed: {result}.",)),
                ),
            ),
            cases=cases_estimate_storage_blocks,
        ),
        Task(
            id="measure_archive_savings",
            traces=(
                (
                    User(
                        (
                            "An archive reduced a file from {original_size} KiB to {compressed_size} KiB. What percentage of the original size was saved? Give two decimal places.",
                            "Give the percent space saved, rounded to two decimals, when compressing {original_size} KiB to {compressed_size} KiB.",
                        )
                    ),
                    Call("measure_archive_savings"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_measure_archive_savings,
        ),
    ),
)


SIMULATIONS = {
    "files_size_conversion": (prepare, resolve),
    "format_binary_size_label": (direct_case, resolve_format_binary_size_label),
    "convert_decimal_storage_units": (
        direct_case,
        resolve_convert_decimal_storage_units,
    ),
    "estimate_storage_blocks": (direct_case, resolve_estimate_storage_blocks),
    "measure_archive_savings": (direct_case, resolve_measure_archive_savings),
}
