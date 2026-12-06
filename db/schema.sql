-- LogiQuery schema: a synthetic tyre-distribution network in India.
-- Re-runnable: data/generate.py executes this file before loading data.

DROP TABLE IF EXISTS shipment_notes, shipments, orders, customers, routes, transporters, distribution_centres CASCADE;

CREATE TABLE distribution_centres (
    dc_id                    integer PRIMARY KEY,
    name                     text    NOT NULL UNIQUE,
    city                     text    NOT NULL,
    state                    text    NOT NULL,
    region                   text    NOT NULL,
    capacity_tonnes_per_day  integer NOT NULL CHECK (capacity_tonnes_per_day > 0),
    opened_on                date    NOT NULL
);

CREATE TABLE transporters (
    transporter_id  integer PRIMARY KEY,
    name            text    NOT NULL UNIQUE,
    vehicle_type    text    NOT NULL CHECK (vehicle_type IN ('LCV', 'MCV', 'HCV')),
    max_load_tonnes numeric(5,1) NOT NULL,
    fleet_size      integer NOT NULL CHECK (fleet_size > 0),
    hq_city         text    NOT NULL,
    onboarded_on    date    NOT NULL
);

CREATE TABLE routes (
    route_id               integer PRIMARY KEY,
    origin_dc_id           integer NOT NULL REFERENCES distribution_centres (dc_id),
    destination_city       text    NOT NULL,
    destination_state      text    NOT NULL,
    destination_region     text    NOT NULL,
    distance_km            integer NOT NULL CHECK (distance_km > 0),
    standard_transit_days  integer NOT NULL CHECK (standard_transit_days > 0),
    UNIQUE (origin_dc_id, destination_city)
);

CREATE TABLE customers (
    customer_id  integer PRIMARY KEY,
    name         text NOT NULL,
    segment      text NOT NULL CHECK (segment IN ('Dealer', 'Fleet operator', 'OEM')),
    city         text NOT NULL,
    state        text NOT NULL,
    region       text NOT NULL
);

CREATE TABLE orders (
    order_id                integer PRIMARY KEY,
    customer_id             integer NOT NULL REFERENCES customers (customer_id),
    order_date              date    NOT NULL,
    product_category        text    NOT NULL,
    quantity_units          integer NOT NULL CHECK (quantity_units > 0),
    weight_tonnes           numeric(7,2) NOT NULL CHECK (weight_tonnes > 0),
    promised_delivery_date  date    NOT NULL
);

CREATE TABLE shipments (
    shipment_id       integer PRIMARY KEY,
    order_id          integer NOT NULL UNIQUE REFERENCES orders (order_id),
    route_id          integer NOT NULL REFERENCES routes (route_id),
    transporter_id    integer NOT NULL REFERENCES transporters (transporter_id),
    status            text    NOT NULL CHECK (status IN ('delivered', 'in_transit', 'cancelled')),
    dispatched_at     timestamp,
    delivered_at      timestamp,
    freight_cost_inr  numeric(12,2),
    CHECK (delivered_at IS NULL OR delivered_at > dispatched_at),
    CHECK ((status = 'delivered') = (delivered_at IS NOT NULL)),
    CHECK ((status = 'cancelled') = (dispatched_at IS NULL))
);

CREATE TABLE shipment_notes (
    note_id      integer PRIMARY KEY,
    shipment_id  integer NOT NULL REFERENCES shipments (shipment_id),
    created_at   timestamp NOT NULL,
    author       text NOT NULL,
    note         text NOT NULL
);

CREATE INDEX ON routes (origin_dc_id);
CREATE INDEX ON orders (customer_id);
CREATE INDEX ON orders (order_date);
CREATE INDEX ON shipments (route_id);
CREATE INDEX ON shipments (transporter_id);
CREATE INDEX ON shipments (dispatched_at);
CREATE INDEX ON shipment_notes (shipment_id);
