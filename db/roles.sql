-- Database-level guardrail: the role the agent connects as.
-- data/generate.py runs this after loading data, then sets the password and
-- grants SELECT on exactly the tables listed in db/data_dictionary.yaml.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'logiquery_ro') THEN
        CREATE ROLE logiquery_ro LOGIN;
    END IF;
END
$$;

ALTER ROLE logiquery_ro NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;

-- Every session starts read-only and is cut off after 5 seconds per statement,
-- even if application code forgets to set these.
ALTER ROLE logiquery_ro SET default_transaction_read_only = on;
ALTER ROLE logiquery_ro SET statement_timeout = '5s';
ALTER ROLE logiquery_ro SET idle_in_transaction_session_timeout = '30s';

-- Start from zero privileges, then allow only schema lookup.
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM logiquery_ro;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO logiquery_ro;
