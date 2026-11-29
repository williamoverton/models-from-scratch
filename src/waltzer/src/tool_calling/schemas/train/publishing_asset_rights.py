from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


LICENSES = {
    "Aster": ("web", "print"),
    "Birch": ("web",),
    "Cove": ("print",),
    "Dune": ("social", "web"),
    "Elm": ("social",),
}


def cases(rng, count):
    for _ in range(count):
        yield {
            "asset": rng.choice(tuple(LICENSES)),
            "use": rng.choice(("web", "print", "social")),
        }


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(asset, use):
    return "permitted" if use in LICENSES[asset] else "not permitted"


ASSET_METADATA = {
    "Aster": ("Illustration by Mara Vale", "illustration desk", "SVG"),
    "Birch": ("Photo by Ivo Dane", "photo desk", "JPEG"),
    "Cove": ("Map by North Quay Studio", "cartography desk", "PDF"),
    "Dune": ("Artwork by Lark Workshop", "art desk", "PNG"),
    "Elm": ("Lettering by Jules Reed", "design desk", "SVG"),
}
REQUESTS = {
    "AR-11": "awaiting a reply",
    "AR-12": "approved",
    "AR-13": "declined",
    "AR-14": "drafted",
}


def cases_get_asset_attribution_credit(rng, count):
    for _ in range(count):
        yield {"asset_id": rng.choice(tuple(ASSET_METADATA))}


def get_asset_attribution_credit(asset_id):
    return ASSET_METADATA[asset_id][0]


def cases_get_license_renewal_contact(rng, count):
    for _ in range(count):
        yield {"asset_id": rng.choice(tuple(ASSET_METADATA))}


def get_license_renewal_contact(asset_id):
    return ASSET_METADATA[asset_id][1]


def cases_check_asset_file_format(rng, count):
    for _ in range(count):
        yield {
            "asset_id": rng.choice(tuple(ASSET_METADATA)),
            "file_format": rng.choice(("PDF", "JPEG", "SVG", "PNG")),
        }


def check_asset_file_format(asset_id, file_format):
    return "matches" if ASSET_METADATA[asset_id][2] == file_format else "does not match"


def cases_find_license_request_status(rng, count):
    for _ in range(count):
        yield {"request_id": rng.choice(tuple(REQUESTS))}


def find_license_request_status(request_id):
    return REQUESTS[request_id]


SCHEMA = Schema(
    id="publishing_asset_rights",
    tools=(
        Tool(
            id="publishing_asset_rights",
            names=(
                "check_asset_rights",
                "check_license_use",
                "verify_asset_license",
                "check_permitted_use",
                "assess_asset_usage_rights",
                "lookup_license_permission",
                "verify_intended_use",
                "determine_asset_permission",
                "inspect_asset_rights",
                "check_use_against_license",
            ),
            descriptions=(
                "Check whether a recorded asset license permits the requested use.",
                "Look up an asset license and check the specified use.",
                "Determine if the asset's recorded license allows the intended use.",
                "Verify a requested use against the asset rights registry.",
                "Assess whether the specified asset is licensed for the given use.",
                "Check the recorded permissions for an asset and use.",
                "Find whether an asset's license permits its intended use.",
                "Compare the requested use with the asset's licensed uses.",
                "Determine permission for a use from the recorded asset license.",
                "Inspect the rights registry for the asset's specified use.",
            ),
            parameters=(
                Parameter(names=("asset", "asset_id")),
                Parameter(names=("use", "intended_use")),
            ),
        ),
        Tool(
            id="get_asset_attribution_credit",
            names=("get_asset_attribution_credit",),
            descriptions=("Return the display credit attached to an asset.",),
            parameters=(Parameter(("asset_id",)),),
        ),
        Tool(
            id="get_license_renewal_contact",
            names=("get_license_renewal_contact",),
            descriptions=(
                "Look up the contact responsible for renewing an asset license.",
            ),
            parameters=(Parameter(("asset_id",)),),
        ),
        Tool(
            id="check_asset_file_format",
            names=("check_asset_file_format",),
            descriptions=("Check whether an asset file matches a required format.",),
            parameters=(Parameter(("asset_id",)), Parameter(("file_format",))),
        ),
        Tool(
            id="find_license_request_status",
            names=("find_license_request_status",),
            descriptions=("Look up the workflow status of a rights request.",),
            parameters=(Parameter(("request_id",)),),
        ),
    ),
    tasks=(
        Task(
            id="rights",
            traces=(
                (
                    User(
                        (
                            "Does the recorded license for asset {asset} permit {use} use? Check the rights registry.",
                            "Check the rights registry: is {use} use permitted for asset {asset}?",
                            "Look up asset {asset} in the rights registry and check permission for {use}.",
                            "Is {asset} licensed for {use} use according to the registry?",
                            "Verify the recorded license permits {use} for asset {asset}.",
                            "Consult the asset rights registry: can {asset} be used for {use}?",
                            "Determine whether {use} is an allowed use of asset {asset} under its recorded license.",
                            "Check if the registry authorizes {use} use of {asset}.",
                            "For asset {asset}, does the registered license allow {use}?",
                            "Assess {use} permission for {asset} using its recorded rights.",
                            "Find whether {asset}'s rights permit the intended {use} use.",
                            "Compare requested {use} use for asset {asset} against the rights registry.",
                        )
                    ),
                    Call("publishing_asset_rights"),
                    Assistant(("The use is {result}.", "License: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_asset_attribution_credit",
            traces=(
                (
                    User(
                        (
                            "What exact caption credit should appear under asset {asset_id}?",
                            "Please quote the byline recorded for {asset_id} in the sample asset registry.",
                        )
                    ),
                    Call("get_asset_attribution_credit"),
                    Assistant(("The required credit is: {result}", "{result}")),
                ),
            ),
            cases=cases_get_asset_attribution_credit,
        ),
        Task(
            id="get_license_renewal_contact",
            traces=(
                (
                    User(
                        (
                            "Which desk handles renewal of the license for {asset_id}?",
                            "To whom should I route a renewal question about asset {asset_id} in the sample registry?",
                        )
                    ),
                    Call("get_license_renewal_contact"),
                    Assistant(("Route the renewal to the {result}.", "{result}")),
                ),
            ),
            cases=cases_get_license_renewal_contact,
        ),
        Task(
            id="check_asset_file_format",
            traces=(
                (
                    User(
                        (
                            "Our layout needs {file_format}. Is {asset_id} stored in that format?",
                            "Does the file recorded for asset {asset_id} match the required {file_format} format?",
                        )
                    ),
                    Call("check_asset_file_format"),
                    Assistant(("Format check: {result}.", "{result}")),
                ),
            ),
            cases=cases_check_asset_file_format,
        ),
        Task(
            id="find_license_request_status",
            traces=(
                (
                    User(
                        (
                            "What stage is rights request {request_id} at in the sample queue?",
                            "Check whether request {request_id} is still in progress or has been decided.",
                        )
                    ),
                    Call("find_license_request_status"),
                    Assistant(("The request is {result}.", "{result}")),
                ),
            ),
            cases=cases_find_license_request_status,
        ),
    ),
)


SIMULATIONS = {
    "publishing_asset_rights": (prepare, resolve),
    "get_asset_attribution_credit": (prepare, get_asset_attribution_credit),
    "get_license_renewal_contact": (prepare, get_license_renewal_contact),
    "check_asset_file_format": (prepare, check_asset_file_format),
    "find_license_request_status": (prepare, find_license_request_status),
}
