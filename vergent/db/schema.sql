-- Vergent schema (see docs/architecture.md §7). Only redacted text is ever stored.

CREATE TABLE IF NOT EXISTS learners (
    learner_id            text PRIMARY KEY CHECK (learner_id ~ '^L-\d{3}$'),
    birth_year            int  NOT NULL,
    diagnoses             text[] NOT NULL CHECK (cardinality(diagnoses) >= 1),
    support_level         text NOT NULL,
    communication_profile text NOT NULL
);

CREATE TABLE IF NOT EXISTS learner_medications (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    learner_id      text NOT NULL REFERENCES learners ON DELETE CASCADE,
    medication_name text NOT NULL,
    dosage          text NOT NULL,
    start_date      date NOT NULL,
    end_date        date CHECK (end_date IS NULL OR end_date >= start_date)
);

CREATE TABLE IF NOT EXISTS home_environments (
    learner_id        text PRIMARY KEY REFERENCES learners ON DELETE CASCADE,
    household_type    text NOT NULL,
    home_languages    text[] NOT NULL,
    siblings          int  NOT NULL CHECK (siblings BETWEEN 0 AND 10),
    routine_stability text NOT NULL,
    notes_redacted    text NOT NULL
);

CREATE TABLE IF NOT EXISTS records (
    id            bigint PRIMARY KEY,
    learner_id    text NOT NULL REFERENCES learners ON DELETE CASCADE,
    record_type   text NOT NULL CHECK (record_type IN ('session_note', 'assessment', 'report')),
    record_date   date NOT NULL,
    title         text NOT NULL,
    body_redacted text NOT NULL
);

CREATE TABLE IF NOT EXISTS interventions (
    id         bigint PRIMARY KEY,
    learner_id text NOT NULL REFERENCES learners ON DELETE CASCADE,
    name       text NOT NULL,
    domain     text NOT NULL,
    start_date date NOT NULL,
    end_date   date CHECK (end_date IS NULL OR end_date >= start_date)
);

CREATE TABLE IF NOT EXISTS progress_measures (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    learner_id      text NOT NULL REFERENCES learners ON DELETE CASCADE,
    intervention_id bigint REFERENCES interventions ON DELETE SET NULL,
    domain          text NOT NULL,
    measure         text NOT NULL,
    score           numeric(5, 1) NOT NULL CHECK (score BETWEEN 0 AND 100),
    measured_at     date NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       text PRIMARY KEY,
    record_id      bigint NOT NULL REFERENCES records ON DELETE CASCADE,
    learner_id     text NOT NULL REFERENCES learners ON DELETE CASCADE,
    chunk_index    int  NOT NULL,
    text           text NOT NULL,
    tsv            tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    -- denormalised filter fields (mirror Pinecone metadata)
    record_type    text NOT NULL,
    record_date    date NOT NULL,
    diagnoses      text[] NOT NULL,
    medications    text[] NOT NULL,
    household_type text NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx         ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_diagnoses_idx   ON chunks USING gin (diagnoses);
CREATE INDEX IF NOT EXISTS chunks_medications_idx ON chunks USING gin (medications);
CREATE INDEX IF NOT EXISTS chunks_learner_idx     ON chunks (learner_id);
CREATE INDEX IF NOT EXISTS chunks_record_date_idx ON chunks (record_date);
CREATE INDEX IF NOT EXISTS records_learner_idx    ON records (learner_id, record_date);
CREATE INDEX IF NOT EXISTS measures_learner_idx   ON progress_measures (learner_id, domain, measured_at);
CREATE INDEX IF NOT EXISTS meds_learner_idx       ON learner_medications (learner_id);
