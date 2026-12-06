-- Ten hand-checked queries to confirm the generated data looks realistic.
-- Run:  psql "postgresql://postgres:postgres@localhost:5433/logiquery" -f db/checks.sql
-- Data snapshot date ("today") is 2026-11-30.

\echo '1. Shipments by status'
SELECT status, count(*) FROM shipments GROUP BY status ORDER BY 2 DESC;

\echo '2. Late-delivery rate by transporter (expect Thar worst, Kaveri best)'
SELECT t.name,
       round(100.0 * avg((s.delivered_at::date > o.promised_delivery_date)::int), 1) AS late_pct,
       count(*) AS delivered
FROM shipments s
JOIN orders o USING (order_id)
JOIN transporters t USING (transporter_id)
WHERE s.status = 'delivered'
GROUP BY t.name ORDER BY late_pct DESC;

\echo '3. DCs with the most late deliveries in Q3 2026 (Jul-Sep)'
SELECT dc.name, count(*) AS late_deliveries
FROM shipments s
JOIN orders o USING (order_id)
JOIN routes r USING (route_id)
JOIN distribution_centres dc ON dc.dc_id = r.origin_dc_id
WHERE s.delivered_at::date > o.promised_delivery_date
  AND s.delivered_at >= '2026-07-01' AND s.delivered_at < '2026-10-01'
GROUP BY dc.name ORDER BY late_deliveries DESC LIMIT 5;

\echo '4. Average delivery time (days) by transporter'
SELECT t.name, round(avg(extract(epoch FROM s.delivered_at - s.dispatched_at) / 86400)::numeric, 2) AS avg_days
FROM shipments s JOIN transporters t USING (transporter_id)
WHERE s.status = 'delivered'
GROUP BY t.name ORDER BY avg_days;

\echo '5. Late rate by destination region (expect North-East highest)'
SELECT r.destination_region,
       round(100.0 * avg((s.delivered_at::date > o.promised_delivery_date)::int), 1) AS late_pct
FROM shipments s JOIN orders o USING (order_id) JOIN routes r USING (route_id)
WHERE s.status = 'delivered'
GROUP BY 1 ORDER BY 2 DESC;

\echo '6. Monsoon effect: late rate by dispatch month'
SELECT extract(month FROM s.dispatched_at)::int AS month,
       round(100.0 * avg((s.delivered_at::date > o.promised_delivery_date)::int), 1) AS late_pct
FROM shipments s JOIN orders o USING (order_id)
WHERE s.status = 'delivered'
GROUP BY 1 ORDER BY 1;

\echo '7. Orders per month (expect Oct-Nov peaks)'
SELECT to_char(order_date, 'YYYY-MM') AS month, count(*) FROM orders GROUP BY 1 ORDER BY 1;

\echo '8. Freight cost per tonne for the 5 busiest routes'
SELECT r.route_id, dc.city || ' -> ' || r.destination_city AS lane, count(*) AS shipments,
       round(sum(s.freight_cost_inr) / sum(o.weight_tonnes), 0) AS inr_per_tonne
FROM shipments s
JOIN orders o USING (order_id)
JOIN routes r USING (route_id)
JOIN distribution_centres dc ON dc.dc_id = r.origin_dc_id
WHERE s.status <> 'cancelled'
GROUP BY r.route_id, lane ORDER BY shipments DESC LIMIT 5;

\echo '9. Still undelivered more than 7 days after dispatch (as of 2026-11-30)'
SELECT count(*) AS stuck_shipments
FROM shipments
WHERE status = 'in_transit' AND dispatched_at < DATE '2026-11-30' - INTERVAL '7 days';

\echo '10. Data integrity: every order has exactly one shipment, no orphan notes'
SELECT (SELECT count(*) FROM orders) AS orders,
       (SELECT count(*) FROM shipments) AS shipments,
       (SELECT count(*) FROM shipment_notes n LEFT JOIN shipments s USING (shipment_id) WHERE s.shipment_id IS NULL) AS orphan_notes;
