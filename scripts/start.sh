#!/bin/bash

# Build Docker images
echo "Building Docker images..."
docker compose build

# Start services
echo "Starting services..."
docker compose up -d

# Wait for Kafka to be ready
echo "Waiting for Kafka to be ready..."
sleep 10

# Show logs
echo "Showing logs..."
docker compose logs -f
