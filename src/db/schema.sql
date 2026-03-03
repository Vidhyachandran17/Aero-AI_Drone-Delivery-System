CREATE TABLE drones (
  drone_id VARCHAR PRIMARY KEY,
  drone_type VARCHAR,
  serial_number VARCHAR,
  last_maintenance TIMESTAMP
);

CREATE TABLE deliveries (
  order_id VARCHAR PRIMARY KEY,
  drone_id VARCHAR REFERENCES drones(drone_id),
  distance_km FLOAT,
  payload_kg FLOAT,
  drone_speed FLOAT,
  weather_condition VARCHAR,
  battery_efficiency FLOAT,
  ETA_actual FLOAT,
  ETA_predicted FLOAT,
  timestamp TIMESTAMP
);

CREATE TABLE images (
  image_id SERIAL PRIMARY KEY,
  drone_id VARCHAR,
  filename VARCHAR,
  s3_key VARCHAR,
  label VARCHAR,
  detected_damage BOOLEAN,
  uploaded_at TIMESTAMP DEFAULT now()
);

CREATE TABLE reports (
  report_id SERIAL PRIMARY KEY,
  order_id VARCHAR,
  s3_key VARCHAR,
  generated_at TIMESTAMP DEFAULT now(),
  email_sent BOOLEAN DEFAULT FALSE
);
