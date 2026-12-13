# VPN and Zero-Trust Network Access Guide

## WireGuard Zero-Trust Client
NovaCorp uses Tailscale Enterprise for zero-trust network access. Authenticate with Okta SSO and a hardware YubiKey; sessions automatically expire every 12 hours.

## Production Bastion Access
Direct SSH to production hosts is disabled. Engineers must request time-bound 2-hour JIT (Just-in-Time) access via `#it-access-requests` with peer approval.
