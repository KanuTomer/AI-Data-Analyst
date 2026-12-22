"""Building blocks for training questions: names, dates, groupings, measures and answers.

Everything here pairs a piece of English with the SQL that means the same thing, so a
question and its query are always built together and cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from random import Random
from typing import Any

TODAY = date(2026, 11, 30)  # the data's snapshot date (db/data_dictionary.yaml)
FIRST, LAST = date(2025, 1, 1), date(2026, 12, 1)  # the data covers [FIRST, LAST)

HAULIERS = {  # short name used in speech -> full name in the database
    "Ganga": "Ganga Roadways", "Deccan": "Deccan Freight Lines", "Sahyadri": "Sahyadri Logistics",
    "Brahmaputra": "Brahmaputra Carriers", "Konkan": "Konkan Express Cargo", "Vindhya": "Vindhya Transport Co",
    "Malabar": "Malabar Movers", "Aravalli": "Aravalli Haulage", "Kaveri": "Kaveri Logistics",
    "Narmada": "Narmada Roadlines", "Himalaya": "Himalaya Freightways", "Coromandel": "Coromandel Carriers",
    "Thar": "Thar Transport Services", "Godavari": "Godavari Goods Movers", "Satpura": "Satpura Logistics",
}
DC_CITIES = ["Gurugram", "Ludhiana", "Jaipur", "Lucknow", "Mumbai", "Pune", "Ahmedabad", "Nagpur", "Indore",
             "Raipur", "Chennai", "Bengaluru", "Hyderabad", "Coimbatore", "Kochi", "Visakhapatnam", "Kolkata",
             "Bhubaneswar", "Patna", "Guwahati"]
CITIES = DC_CITIES + ["Bhopal", "Jamshedpur", "Ranchi", "Siliguri", "Chandigarh", "Delhi", "Amritsar", "Jodhpur",
                      "Dehradun", "Agra", "Kanpur", "Varanasi", "Vijayawada", "Mysuru", "Thiruvananthapuram",
                      "Madurai", "Panaji", "Surat", "Vadodara", "Nashik"]
STATES = ["Maharashtra", "Tamil Nadu", "Uttar Pradesh", "Gujarat", "Karnataka", "Kerala", "West Bengal",
          "Rajasthan", "Madhya Pradesh", "Jharkhand", "Andhra Pradesh", "Telangana", "Odisha", "Punjab"]
ZONES = ["North", "South", "East", "West", "Central", "North-East"]
PRODUCTS = ["Passenger car tyres", "Two-wheeler tyres", "Truck and bus tyres", "Tractor tyres", "Off-highway tyres"]
SEGMENTS = {"Dealer": "dealers", "Fleet operator": "fleet operators", "OEM": "OEMs"}
VEHICLES = {"LCV": "light trucks (LCV)", "MCV": "medium trucks (MCV)", "HCV": "heavy trucks (HCV)"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


# --- plain-English formatting ------------------------------------------------------------

def num(v: Any) -> str:
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, date):
        return f"{v.day} {MONTHS[v.month - 1]} {v.year}"
    if isinstance(v, str):
        return v
    text = f"{float(v):,.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def listing(items: Sequence[Any]) -> str:
    words = [str(i) for i in items]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def plural(n: Any, one: str, many: str | None = None) -> str:
    return f"{num(n)} {one if n == 1 else many or one + 's'}"


# --- dates -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Period:
    text: str      # "in FY 2025-26"
    start: date
    end: date      # exclusive
    rolling: int | None = None  # "the last N days" is written relative to the snapshot date

    def where(self, column: str) -> str:
        if self.rolling:
            return f"{column}{'::date' if column.endswith('_at') else ''} > DATE '{TODAY}' - {self.rolling}"
        return f"{column} >= '{self.start}' AND {column} < '{self.end}'"


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    return date(d.year + m // 12, m % 12 + 1, 1)


def month(year: int, m: int) -> Period:
    start = date(year, m, 1)
    return Period(f"in {MONTHS[m - 1]} {year}", start, _add_months(start, 1))


def fy_quarter(fy: int, q: int) -> Period:
    """Indian financial year: Q1 is April to June, Q4 is January to March of the next year."""
    start = _add_months(date(fy, 4, 1), 3 * (q - 1))
    return Period(f"in Q{q} of FY {fy}-{(fy + 1) % 100:02d}", start, _add_months(start, 3))


def fy(year: int) -> Period:
    return Period(f"in FY {year}-{(year + 1) % 100:02d}", date(year, 4, 1), date(year + 1, 4, 1))


def full_periods() -> list[Period]:
    """Every complete period worth asking about."""
    months = [month(2025, m) for m in range(1, 13)] + [month(2026, m) for m in range(1, 12)]
    quarters = [fy_quarter(2025, q) for q in (1, 2, 3, 4)] + [fy_quarter(2026, q) for q in (1, 2)]
    return months + quarters


def pick_period(r: Random) -> Period:
    kind = r.choices(["month", "quarter", "fy", "year", "half", "relative", "rolling", "range"],
                     [18, 28, 14, 10, 8, 10, 8, 8])[0]
    if kind == "month":
        return r.choice(full_periods()[:23])
    if kind == "quarter":
        return r.choice(full_periods()[23:])
    if kind == "fy":
        return r.choice([fy(2025), Period("in FY 2026-27 so far", date(2026, 4, 1), date(2027, 4, 1)),
                         Period("this financial year", date(2026, 4, 1), date(2027, 4, 1)),
                         Period("last financial year", date(2025, 4, 1), date(2026, 4, 1))])
    if kind == "year":
        return r.choice([Period("in 2025", date(2025, 1, 1), date(2026, 1, 1)),
                         Period("so far in 2026", date(2026, 1, 1), date(2027, 1, 1)),
                         Period("in calendar 2025", date(2025, 1, 1), date(2026, 1, 1))])
    if kind == "half":
        return r.choice([Period("in the first half of FY 2025-26", date(2025, 4, 1), date(2025, 10, 1)),
                         Period("in H2 of FY 2025-26", date(2025, 10, 1), date(2026, 4, 1)),
                         Period("in the first half of FY 2026-27", date(2026, 4, 1), date(2026, 10, 1))])
    if kind == "relative":
        return r.choice([Period("last month", date(2026, 10, 1), date(2026, 11, 1)),
                         Period("this month", date(2026, 11, 1), date(2026, 12, 1))])
    if kind == "rolling":
        n = r.choice([7, 10, 14, 45, 60, 90, 120])
        return Period(f"in the last {n} days", TODAY - timedelta(n - 1), TODAY + timedelta(1), n)
    start = FIRST + timedelta(r.randrange(0, 600))
    end = start + timedelta(r.choice([20, 30, 45, 60]))
    return Period(f"between {num(start)} and {num(end)}", start, end + timedelta(1))


# --- joins -------------------------------------------------------------------------------

_JOINS = {
    "o": "JOIN orders o USING (order_id)",
    "c": "JOIN customers c USING (customer_id)",
    "r": "JOIN routes r USING (route_id)",
    "dc": "JOIN distribution_centres dc ON dc.dc_id = r.origin_dc_id",
    "t": "JOIN transporters t USING (transporter_id)",
}


def joins(needs: str) -> str:
    """FROM clause starting at shipments, adding the tables that other tables depend on."""
    want = set(needs.split())
    if "c" in want:
        want.add("o")
    if "dc" in want:
        want.add("r")
    return "\n".join(["FROM shipments s"] + [sql for alias, sql in _JOINS.items() if alias in want])


def where(*conditions: str) -> str:
    kept = [c for c in conditions if c]
    return "WHERE " + "\n  AND ".join(kept) if kept else ""


def sql(*lines: str) -> str:
    return "\n".join(line for line in lines if line)


# --- groupings and filters ---------------------------------------------------------------

@dataclass(frozen=True)
class Dim:
    column: str
    alias: str
    needs: str
    one: tuple[str, ...]   # words for a single group
    many: tuple[str, ...]
    size: int


DIMS = {
    "haulier": Dim("t.name", "transporter", "t", ("haulier", "transporter", "carrier"),
                   ("hauliers", "transporters", "carriers"), 15),
    "dc": Dim("dc.name", "distribution_centre", "dc", ("hub", "DC", "distribution centre"),
              ("hubs", "DCs", "distribution centres"), 20),
    "zone": Dim("r.destination_region", "destination_zone", "r", ("destination zone", "zone we deliver to"),
                ("destination zones", "zones we deliver to"), 6),
    "origin_zone": Dim("dc.region", "origin_zone", "dc", ("origin zone", "zone we ship from"),
                       ("origin zones", "zones we ship from"), 6),
    "segment": Dim("c.segment", "segment", "c", ("customer segment",), ("customer segments",), 3),
    "product": Dim("o.product_category", "product_category", "o", ("product category", "tyre category"),
                   ("product categories", "tyre categories"), 5),
    "vehicle": Dim("t.vehicle_type", "vehicle_type", "t", ("vehicle type", "truck class"),
                   ("vehicle types", "truck classes"), 3),
    "state": Dim("r.destination_state", "destination_state", "r", ("destination state", "state we deliver to"),
                 ("destination states", "states we deliver to"), 21),
    "city": Dim("r.destination_city", "destination_city", "r", ("destination city",), ("destination cities",), 40),
}


@dataclass(frozen=True)
class Filter:
    text: str = ""
    condition: str = ""
    needs: str = ""
    kind: str = ""


NO_FILTER = Filter()


def pick_filter(r: Random, exclude: str = "") -> Filter:
    clash = {"vehicle": "haulier", "haulier": "vehicle", "state": "zone city", "zone": "state city",
             "city": "zone state", "origin_zone": "dc", "dc": "origin_zone"}
    banned = {exclude, *clash.get(exclude, "").split()}
    kind = r.choice([k for k in ("haulier", "dc", "zone", "segment", "product", "vehicle", "state", "city")
                     if k not in banned])
    if kind == "haulier":
        short, full = r.choice(list(HAULIERS.items()))
        if r.random() < 0.6:  # people say "Thar", the database says "Thar Transport Services"
            return Filter(r.choice([f"for {short}", f"with {short}"]), f"t.name ILIKE '%{short}%'", "t", kind)
        return Filter(f"for {full}", f"t.name = '{full}'", "t", kind)
    if kind == "dc":
        city = r.choice(DC_CITIES)
        return Filter(r.choice([f"out of {city} DC", f"from our {city} hub"]), f"dc.name = '{city} DC'", "dc", kind)
    if kind == "zone":
        zone = r.choice(ZONES)
        return Filter(r.choice([f"into the {zone} zone", f"to the {zone}"]), f"r.destination_region = '{zone}'",
                      "r", kind)
    if kind == "segment":
        value, text = r.choice(list(SEGMENTS.items()))
        return Filter(f"for {text}", f"c.segment = '{value}'", "c", kind)
    if kind == "product":
        value = r.choice(PRODUCTS)
        return Filter(f"of {value[0].lower() + value[1:]}", f"o.product_category = '{value}'", "o", kind)
    if kind == "vehicle":
        value, text = r.choice(list(VEHICLES.items()))
        return Filter(f"on {text}", f"t.vehicle_type = '{value}'", "t", kind)
    if kind == "state":
        value = r.choice(STATES)
        return Filter(f"into {value}", f"r.destination_state = '{value}'", "r", kind)
    value = r.choice(CITIES)
    return Filter(f"to {value}", f"r.destination_city = '{value}'", "r", kind)


# --- measures ----------------------------------------------------------------------------

LATE = "s.delivered_at::date > o.promised_delivery_date"
DAYS = "extract(epoch FROM s.delivered_at - s.dispatched_at) / 86400"
DELIVERED = "s.status = 'delivered'"
SENT = "s.status <> 'cancelled'"


@dataclass(frozen=True)
class Measure:
    expr: str
    alias: str
    needs: str
    base: tuple[str, ...]
    date: str              # which date a period refers to
    names: tuple[str, ...]  # noun phrases, without "the"
    show: Callable[[Any], str]
    more: str = "highest"
    less: str = "lowest"
    thresholds: tuple[float, ...] = ()
    additive: bool = False
    basis: str = field(default="")

    @property
    def raw(self) -> str:
        """The expression without its rounding, for comparisons and further arithmetic."""
        return self.expr[6:-4] if self.expr.startswith("round(") else self.expr


def _pct(v: Any) -> str:
    return f"{num(v)}%"


def _inr(v: Any) -> str:
    return f"INR {num(v)}"


def _days(v: Any) -> str:
    return f"{num(v)} days"


def _tonnes(v: Any) -> str:
    return f"{num(v)} tonnes"


MEASURES = {
    "late_rate": Measure(f"round(100.0 * avg(({LATE})::int), 2)", "late_pct", "o", (DELIVERED,), "s.delivered_at",
                         ("late-delivery rate", "late rate", "percentage of deliveries that were late"), _pct,
                         thresholds=(15, 20, 25), basis="by delivery date"),
    "on_time": Measure("round(100.0 * avg((s.delivered_at::date <= o.promised_delivery_date)::int), 2)",
                       "on_time_pct", "o", (DELIVERED,), "s.delivered_at",
                       ("on-time rate", "on-time percentage", "on-time delivery performance"), _pct,
                       thresholds=(75, 80, 85), basis="by delivery date"),
    "late_count": Measure("count(*)", "late_deliveries", "o", (DELIVERED, LATE), "s.delivered_at",
                          ("number of late deliveries", "count of broken delivery promises"),
                          lambda v: plural(v, "late delivery", "late deliveries"), additive=True,
                          basis="by delivery date"),
    "deliveries": Measure("count(*)", "deliveries", "", (DELIVERED,), "s.delivered_at",
                          ("number of deliveries", "number of completed deliveries"),
                          lambda v: plural(v, "delivery", "deliveries"), additive=True, basis="by delivery date"),
    "dispatched": Measure("count(*)", "shipments", "", (SENT,), "s.dispatched_at",
                          ("number of consignments dispatched", "number of shipments sent out"),
                          lambda v: plural(v, "shipment"), additive=True, basis="by dispatch date"),
    "freight": Measure("round(sum(s.freight_cost_inr), 2)", "freight_cost_inr", "", (SENT,), "s.dispatched_at",
                       ("total freight cost", "freight spend", "freight bill"), _inr, additive=True,
                       basis="by dispatch date"),
    "avg_freight": Measure("round(avg(s.freight_cost_inr), 2)", "avg_freight_inr", "", (SENT,), "s.dispatched_at",
                           ("average freight cost per shipment", "average freight per consignment"), _inr,
                           thresholds=(15000, 25000, 40000), basis="by dispatch date"),
    "per_tonne": Measure("round(sum(s.freight_cost_inr) / sum(o.weight_tonnes), 2)", "inr_per_tonne", "o", (SENT,),
                         "s.dispatched_at", ("freight cost per tonne", "cost per tonne moved"), _inr,
                         thresholds=(3000, 4000, 5000), basis="by dispatch date"),
    "per_tkm": Measure("round(sum(s.freight_cost_inr) / sum(o.weight_tonnes * r.distance_km), 2)", "inr_per_tonne_km",
                       "o r", (SENT,), "s.dispatched_at",
                       ("freight cost per tonne-kilometre", "cost per tonne-km"), _inr, basis="by dispatch date"),
    "per_tyre": Measure("round(sum(s.freight_cost_inr) / sum(o.quantity_units), 2)", "inr_per_tyre", "o", (SENT,),
                        "s.dispatched_at", ("freight cost per tyre", "freight paid per tyre moved"), _inr,
                        basis="by dispatch date"),
    "per_km": Measure("round(sum(s.freight_cost_inr) / sum(r.distance_km), 2)", "inr_per_km", "r", (SENT,),
                      "s.dispatched_at", ("freight cost per kilometre", "cost per km run"), _inr,
                      basis="by dispatch date"),
    "tonnes": Measure("sum(o.weight_tonnes)", "tonnes", "o", (SENT,), "s.dispatched_at",
                      ("tonnage dispatched", "weight sent out"), _tonnes,
                      additive=True, basis="by dispatch date"),
    "tyres": Measure("sum(o.quantity_units)", "tyres", "o", (SENT,), "s.dispatched_at",
                     ("number of tyres dispatched", "number of tyres shipped"), lambda v: f"{num(v)} tyres",
                     additive=True, basis="by dispatch date"),
    "avg_days": Measure(f"round(avg({DAYS})::numeric, 2)", "avg_delivery_days", "", (DELIVERED,), "s.delivered_at",
                        ("average delivery time", "average time from dispatch to delivery"), _days,
                        "slowest", "fastest", basis="by delivery date"),
    "median_days": Measure(f"round(percentile_cont(0.5) WITHIN GROUP (ORDER BY {DAYS})::numeric, 2)",
                           "median_delivery_days", "", (DELIVERED,), "s.delivered_at",
                           ("median delivery time", "median time from dispatch to delivery"), _days,
                           "slowest", "fastest", basis="by delivery date"),
    "p90_days": Measure(f"round(percentile_cont(0.9) WITHIN GROUP (ORDER BY {DAYS})::numeric, 2)",
                        "p90_delivery_days", "", (DELIVERED,), "s.delivered_at",
                        ("90th-percentile delivery time",), _days, "slowest", "fastest",
                        basis="by delivery date"),
    "avg_delay": Measure("round(avg(s.delivered_at::date - o.promised_delivery_date), 2)", "avg_days_late", "o",
                         (DELIVERED, LATE), "s.delivered_at",
                         ("average delay on late deliveries", "average number of days late, among late deliveries"),
                         _days, "longest", "shortest", basis="by delivery date"),
    "cancel_rate": Measure("round(100.0 * avg((s.status = 'cancelled')::int), 2)", "cancelled_pct", "o", (),
                           "o.order_date", ("cancellation rate", "share of orders cancelled"), _pct,
                           thresholds=(2, 3, 4), basis="by order date"),
    "over_plan": Measure("round(100.0 * avg((s.delivered_at::date - s.dispatched_at::date > r.standard_transit_days)::int), 2)",
                         "over_plan_pct", "r", (DELIVERED,), "s.delivered_at",
                         ("share of deliveries that took longer than the planned transit time",
                          "percentage of trips that overran the standard transit days"), _pct,
                         basis="by delivery date"),
    "dispatch_lag": Measure("round(avg(s.dispatched_at::date - o.order_date), 2)", "avg_days_to_dispatch", "o",
                            (SENT,), "s.dispatched_at",
                            ("average number of days from order to dispatch", "average wait between order and dispatch"), _days,
                            "longest", "shortest", basis="by dispatch date"),
    "avg_weight": Measure("round(avg(o.weight_tonnes), 2)", "avg_tonnes", "o", (SENT,), "s.dispatched_at",
                          ("average load per consignment", "average shipment weight"), _tonnes,
                          "heaviest", "lightest", basis="by dispatch date"),
    "avg_km": Measure("round(avg(r.distance_km), 2)", "avg_km", "r", (SENT,), "s.dispatched_at",
                      ("average haul length", "average distance per consignment"),
                      lambda v: f"{num(v)} km", "longest", "shortest", basis="by dispatch date"),
    "customers": Measure("count(DISTINCT o.customer_id)", "customers", "o", (DELIVERED,), "s.delivered_at",
                         ("number of different customers delivered to", "number of distinct customers served"),
                         lambda v: plural(v, "customer"), basis="by delivery date"),
}
