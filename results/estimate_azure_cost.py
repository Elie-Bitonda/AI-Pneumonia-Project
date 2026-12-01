from pathlib import Path
import json
import pandas as pd

OUT = Path("results/deployment")

prices = pd.read_csv(
    OUT / "azure_retail_pricing.csv"
)

def rate(service, sku, meter):
    rows = prices[
        (prices["serviceName"] == service)
        & (prices["skuName"] == sku)
        & (prices["meterName"] == meter)
        & (prices["currencyCode"] == "USD")
        & (prices["type"] == "Consumption")
    ]

    assert len(rows) == 1, (meter, len(rows))

    return float(rows.iloc[0]["retailPrice"])

cpu_active = rate(
    "Azure Container Apps", "Standard",
    "Standard vCPU Active Usage"
)

cpu_idle = rate(
    "Azure Container Apps", "Standard",
    "Standard vCPU Idle Usage"
)

memory_active = rate(
    "Azure Container Apps", "Standard",
    "Standard Memory Active Usage"
)

memory_idle = rate(
    "Azure Container Apps", "Standard",
    "Standard Memory Idle Usage"
)

request_rate = rate(
    "Azure Container Apps", "Standard",
    "Standard Requests"
)

registry_daily = rate(
    "Container Registry", "Basic",
    "Basic Registry Unit"
)

DAYS = 30
MONTH_SECONDS = DAYS * 24 * 3600
CPU = 1
MEMORY = 2

ASSUMED_ACTIVE_SECONDS = 2.0

FREE_CPU = 180000
FREE_MEMORY = 360000
FREE_REQUESTS = 2000000

registry = registry_daily * DAYS

def estimate(name, requests, active_seconds):

    active = min(MONTH_SECONDS, active_seconds)
    idle = MONTH_SECONDS - active

    cpu_cost = CPU * (
        active * cpu_active
        + idle * cpu_idle
    )

    memory_cost = MEMORY * (
        active * memory_active
        + idle * memory_idle
    )

    request_cost = (
        requests / 1_000_000
    ) * request_rate

    gross = (
        cpu_cost + memory_cost
        + request_cost + registry
    )

    # Illustrative allocation: idle usage first.
    free_idle_seconds = min(
        idle, FREE_CPU / CPU
    )

    free_active_seconds = min(
        active,
        max(0, FREE_CPU / CPU - free_idle_seconds)
    )

    cpu_discount = CPU * (
        free_idle_seconds * cpu_idle
        + free_active_seconds * cpu_active
    )

    assert memory_active == memory_idle

    memory_discount = min(
        MEMORY * MONTH_SECONDS, FREE_MEMORY
    ) * memory_active

    request_discount = (
        min(requests, FREE_REQUESTS)
        / 1_000_000
    ) * request_rate

    net = (
        gross - cpu_discount
        - memory_discount - request_discount
    )

    return {
        "scenario": name,
        "monthly_requests": requests,
        "active_hours": active / 3600,
        "idle_hours": idle / 3600,
        "cpu_usd": cpu_cost,
        "memory_usd": memory_cost,
        "registry_usd": registry,
        "requests_usd": request_cost,
        "gross_monthly_usd": gross,
        "illustrative_after_free_grant_usd": net,
        "gross_per_1000_requests_usd": (
            gross * 1000 / requests
            if requests else None
        )
    }

rows = []

for requests in [0, 1000, 10000, 100000]:

    rows.append(
        estimate(
            f"{requests}_monthly_requests",
            requests,
            requests * ASSUMED_ACTIVE_SECONDS
        )
    )

rows.append(
    estimate(
        "continuously_active_compute_only",
        0,
        MONTH_SECONDS
    )
)

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "azure_cost_scenarios.csv",
    index=False
)

protocol = {
    "region": "centralindia",
    "plan": "Consumption",
    "currency": "USD",
    "month_days": DAYS,
    "vcpu": CPU,
    "memory_gib": MEMORY,
    "min_replicas": 1,
    "max_replicas": 1,
    "registry_sku": "Basic",
    "pricing_source": (
        "https://prices.azure.com/api/retail/prices"
    ),
    "billing_reference": (
        "https://learn.microsoft.com/azure/"
        "container-apps/billing"
    ),
    "pricing_input": "azure_retail_pricing.csv",
    "active_seconds_per_request_assumption": (
        ASSUMED_ACTIVE_SECONDS
    ),
    "measured_supported_mean_latency_ms": (
        1667.166
    ),
    "end_to_end_latency_is_billable_time": False,
    "monthly_free_vcpu_seconds": FREE_CPU,
    "monthly_free_gib_seconds": FREE_MEMORY,
    "monthly_free_requests": FREE_REQUESTS,
    "free_grant_assumption": (
        "Full subscription allowance available; "
        "illustrative idle-first allocation."
    ),
    "rates": {
        "cpu_active": cpu_active,
        "cpu_idle": cpu_idle,
        "memory_active": memory_active,
        "memory_idle": memory_idle,
        "requests_per_million": request_rate,
        "registry_daily": registry_daily
    },
    "excluded_costs": [
        "Other Azure applications and resources",
        "Additional registry storage",
        "Networking and egress",
        "Monitoring and logging",
        "Taxes",
        "Student credits"
    ],
    "actual_invoice_verified": False,
    "limitations": (
        "Scenario-based retail cost estimate. "
        "Idle eligibility, active replica time "
        "and actual invoice are not measured."
    )
}

with open(
    OUT / "azure_cost_protocol.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(protocol, f, indent=2)

print("\n===== AZURE COST BENCHMARK =====")

columns = [
    "scenario",
    "active_hours",
    "gross_monthly_usd",
    "illustrative_after_free_grant_usd",
    "gross_per_1000_requests_usd"
]

print(
    df[columns].round(4).to_string(index=False)
)

print("\nCost calculation completed.")
print("Evidence directory:", OUT.resolve())

