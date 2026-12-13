# CI/CD and Production Deployment Guide

## Release Pipeline
All pull requests targeting `main` must pass unit tests, integration tests, static linting, and receive at least 2 code-owner approvals before merge.

## Canary Rollout
Production deployments roll out automatically to 5% of traffic for 20 minutes. If error rate exceeds 0.5% or p95 latency increases by more than 25%, Argo Rollouts triggers an automatic rollback.

## Deployment Freeze
Production deploys are frozen on Fridays after 2:00 PM UTC and during the last week of December unless approved by the VP of Engineering.
