"""Generate a realistic 32-document company corpus across 5 departments.

Departments: HR, Finance, Engineering, Legal, IT.
Formats: Markdown (.md), Plain Text (.txt), PDF (.pdf), DOCX (.docx).
Sensitivity levels: public, internal, confidential, restricted (plus 1 document
with intentionally omitted access rules to test fail-closed restrictive defaults).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

ALL_ROLES = ["intern", "employee", "engineer", "hr", "finance", "legal", "it", "exec"]
FTE_ROLES = ["employee", "engineer", "hr", "finance", "legal", "it", "exec"]

DOCUMENTS: list[dict[str, Any]] = [
    # ===================== HR (7 docs) =====================
    {
        "doc_id": "hr_travel_policy",
        "filename": "hr_travel_policy.md",
        "format": "md",
        "title": "Travel and Expense Policy",
        "department": "HR",
        "sensitivity": "internal",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-15",
        "content": """# Travel and Expense Policy

## Overview
This policy governs business travel, lodging, meals, and expense reimbursement for all employees and interns at NovaCorp.

## Flights and Rail
Domestic flights must be booked in Economy class at least 14 days in advance via the NovaTravel portal. International flights over 8 hours qualify for Premium Economy with manager approval.

## Lodging
Hotel stays are capped at $220 per night in Tier-1 cities (New York, San Francisco, London, Singapore) and $160 per night in all other cities.

## Meals
Employees can claim up to $75 per day for meals while travelling on company business. Alcohol is not reimbursable under standard meal allowances.

| Expense Category | Daily Limit | Receipt Required |
| --- | --- | --- |
| Meals | $75 | Over $25 |
| Local Transit | $60 | Always |
| Lodging (Tier-1) | $220 | Always |
| Lodging (Standard) | $160 | Always |

## Reimbursement Timeline
Expense reports must be submitted within 30 days of trip completion. Approved reimbursements are paid within 10 business days via payroll.
""",
    },
    {
        "doc_id": "hr_pto_policy",
        "filename": "hr_pto_policy.md",
        "format": "md",
        "title": "Paid Time Off and Leave Policy",
        "department": "HR",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-10",
        "content": """# Paid Time Off and Leave Policy

## Annual PTO Allowance
Full-time employees accrue 22 days of Paid Time Off (PTO) per calendar year. Up to 5 unused PTO days may be carried over into Q1 of the following year.

## Sick Leave
All full-time employees and interns receive 10 paid sick days per year. A medical certificate is required for absences exceeding 3 consecutive workdays.

## Parental Leave
NovaCorp provides 16 weeks of fully paid parental leave for primary caregivers and 8 weeks of fully paid leave for secondary caregivers after 6 months of tenure.

## Public Holidays
NovaCorp observes 11 company-wide public holidays per year plus 2 floating cultural holidays.
""",
    },
    {
        "doc_id": "hr_remote_work",
        "filename": "hr_remote_work.docx",
        "format": "docx",
        "title": "Hybrid and Remote Work Guidelines",
        "department": "HR",
        "sensitivity": "internal",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-02-01",
        "content": """# Hybrid and Remote Work Guidelines

## Core Attendance
Hybrid employees are expected in their assigned hub office on Tuesdays and Thursdays. Core collaboration hours are 10:00 AM to 4:00 PM local hub time.

## Home Office Stipend
New full-time employees receive a one-time $1,200 home office equipment stipend during their first 90 days. Interns receive a $300 ergonomic accessories stipend.

## Work From Anywhere
Employees may work remotely from an approved international location for up to 20 business days per calendar year with prior HR and manager approval.
""",
    },
    {
        "doc_id": "hr_onboarding_checklist",
        "filename": "hr_onboarding_checklist.txt",
        "format": "txt",
        "title": "New Hire Onboarding Checklist",
        "department": "HR",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-20",
        "content": """# New Hire Onboarding Checklist

## Day 1 Setup
Collect your company laptop and security badge from the IT Helpdesk on Floor 3. Complete mandatory SSO and YubiKey enrollment within 24 hours.

## First Week Training
All new hires must complete Security Awareness Training (Course SEC-101) and Code of Conduct Training (Course HR-102) within their first 7 business days.

## Buddy Program
Every new hire and intern is paired with an onboarding buddy for their first 60 days. Weekly check-ins are scheduled automatically.
""",
    },
    {
        "doc_id": "hr_performance_reviews",
        "filename": "hr_performance_reviews.md",
        "format": "md",
        "title": "Performance Review and Promotion Cycle",
        "department": "HR",
        "sensitivity": "internal",
        "allowed_roles": FTE_ROLES,
        "last_updated": "2026-02-12",
        "content": """# Performance Review and Promotion Cycle

## Review Cadence
Formal performance reviews occur twice per year in March and September. Calibration sessions run during the second week of each review month.

## Rating Scale
NovaCorp uses a 4-point rating scale: Developing (1), Meets Expectations (2), Exceeds Expectations (3), and Redefines Excellence (4).

## Promotion Eligibility
Employees must maintain a rating of 3 or higher for two consecutive cycles to be nominated for promotion to Senior or Staff levels.
""",
    },
    {
        "doc_id": "hr_executive_compensation",
        "filename": "hr_executive_compensation.md",
        "format": "md",
        "title": "Executive Compensation and Bonus Bands 2026",
        "department": "HR",
        "sensitivity": "restricted",
        "allowed_roles": ["hr", "exec"],
        "last_updated": "2026-03-01",
        "content": """# Executive Compensation and Bonus Bands 2026

## VP and C-Suite Base Salaries
VP base salary bands range from $310,000 to $385,000. C-Suite base salaries range from $420,000 to $550,000, with the CEO base salary set at $540,000.

## Performance Bonus Targets
VP roles carry a 30% annual cash bonus target tied to ARR growth. C-Suite roles carry a 50% annual cash bonus target plus 4-year RSU grants.

## Severance Terms
Executive severance provides 9 months of base salary continuation and 12 months of COBRA health coverage upon termination without cause.
""",
    },
    {
        "doc_id": "hr_learning_budget",
        "filename": "hr_learning_budget.pdf",
        "format": "pdf",
        "title": "Learning and Development Stipend Policy",
        "department": "HR",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-25",
        "content": """# Learning and Development Stipend Policy

## Annual Allowance
Full-time employees receive an annual Learning and Development (L&D) budget of $2,500 per calendar year for books, online courses, certifications, and conferences.

## Approval Process
Purchases under $500 are pre-approved and can be expensed directly under code LD-2026. Conferences exceeding $500 require manager sign-off 30 days prior to registration.

## Intern Eligibility
Interns are eligible for up to $250 in technical books and online course subscriptions during their internship term.
""",
    },
    # ===================== FINANCE (7 docs) =====================
    {
        "doc_id": "fin_q3_revenue_report",
        "filename": "fin_q3_revenue_report.md",
        "format": "md",
        "title": "Q3 2026 Financial Revenue Report",
        "department": "Finance",
        "sensitivity": "confidential",
        "allowed_roles": ["finance", "exec"],
        "last_updated": "2026-10-15",
        "content": """# Q3 2026 Financial Revenue Report

## Headline Results
Total Q3 2026 revenue reached $48.6 million, representing 22% year-over-year growth compared to $39.8 million in Q3 2025. Gross margin improved to 78.4%.

## Segment Breakdown
| Segment | Q3 2026 Revenue | YoY Growth | Gross Margin |
| --- | --- | --- | --- |
| Enterprise SaaS | $34.2M | 26% | 82.1% |
| Mid-Market | $10.9M | 15% | 74.0% |
| Professional Services | $3.5M | 9% | 55.2% |

## Cash Position
Operating cash flow was $9.4 million in Q3, bringing total cash and marketable securities to $112.5 million as of September 30, 2026.
""",
    },
    {
        "doc_id": "fin_q4_forecast",
        "filename": "fin_q4_forecast.md",
        "format": "md",
        "title": "Q4 2026 Revenue Forecast and Burn Plan",
        "department": "Finance",
        "sensitivity": "restricted",
        "allowed_roles": ["finance", "exec"],
        "last_updated": "2026-11-01",
        "content": """# Q4 2026 Revenue Forecast and Burn Plan

## Revenue Guidance
Projected Q4 2026 revenue is $52.8 million, with an upside case of $55.0 million driven by enterprise renewals. Net Dollar Retention is forecast at 118%.

## Operating Expenses
Planned Q4 operating expenses are $39.2 million, including $18.5 million in R&D and $14.1 million in Sales and Marketing. Net monthly burn is projected to remain cash-flow positive at +$3.1 million per month.
""",
    },
    {
        "doc_id": "fin_procurement_policy",
        "filename": "fin_procurement_policy.md",
        "format": "md",
        "title": "Vendor Procurement and Approval Policy",
        "department": "Finance",
        "sensitivity": "internal",
        "allowed_roles": FTE_ROLES,
        "last_updated": "2026-02-18",
        "content": """# Vendor Procurement and Approval Policy

## Approval Thresholds
All new software and vendor contracts must follow tiered approval limits before signing.

| Contract Value (Annual) | Required Approver | Security Review |
| --- | --- | --- |
| Under $10,000 | Department Manager | Self-assessment |
| $10,000 - $50,000 | VP + Finance Controller | Standard InfoSec |
| Over $50,000 | CFO + Legal Counsel | Full SOC2 Audit |

## Purchase Orders
A Purchase Order (PO) is mandatory for all invoices exceeding $5,000. Standard vendor payment terms are Net 45 days.
""",
    },
    {
        "doc_id": "fin_corporate_card",
        "filename": "fin_corporate_card.txt",
        "format": "txt",
        "title": "Corporate Credit Card Policy",
        "department": "Finance",
        "sensitivity": "internal",
        "allowed_roles": FTE_ROLES,
        "last_updated": "2026-01-30",
        "content": """# Corporate Credit Card Policy

## Eligibility and Limits
Full-time employees at Manager level and above may request a NovaCorp corporate card. Default monthly credit limits are $5,000 for Managers and $15,000 for Directors.

## Prohibited Charges
Personal purchases, cash advances, cryptocurrency transactions, and gift cards over $100 are strictly prohibited on corporate cards.

## Monthly Reconciliation
Cardholders must upload itemized receipts in Expensify by the 5th business day of each month. Repeated late reconciliations result in card suspension.
""",
    },
    {
        "doc_id": "fin_audit_controls",
        "filename": "fin_audit_controls.docx",
        "format": "docx",
        "title": "Internal Financial Audit Controls (SOX Readiness)",
        "department": "Finance",
        "sensitivity": "confidential",
        "allowed_roles": ["finance", "legal", "exec"],
        "last_updated": "2026-04-10",
        "content": """# Internal Financial Audit Controls (SOX Readiness)

## Segregation of Duties
No single employee may both create a vendor record and approve invoice disbursements. Journal entries above $25,000 require dual sign-off from the Controller.

## Quarterly Access Reviews
Finance system access (NetSuite, Stripe, Bill.com) is audited every quarter. Terminated user accounts must be revoked within 4 hours of HR notification.
""",
    },
    {
        "doc_id": "fin_ma_pipeline",
        "filename": "fin_ma_pipeline.md",
        "format": "md",
        "title": "Project Falcon - M&A Acquisition Target Brief",
        "department": "Finance",
        "sensitivity": "restricted",
        "allowed_roles": ["exec"],
        "last_updated": "2026-10-28",
        "content": """# Project Falcon - M&A Acquisition Target Brief

## Target Overview
NovaCorp is evaluating an acquisition of VectorPulse Inc. (codename Project Falcon) for an indicative offer price of $68 million in cash and stock.

## Due Diligence Status
Financial due diligence is scheduled to conclude on December 20, 2026. Board vote is targeted for January 12, 2027. Strict NDA applies; disclosure outside the executive committee is prohibited.
""",
    },
    {
        "doc_id": "fin_pricing_tiers",
        "filename": "fin_pricing_tiers.pdf",
        "format": "pdf",
        "title": "NovaCorp SaaS Public Pricing Tiers 2026",
        "department": "Finance",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-03-15",
        "content": """# NovaCorp SaaS Public Pricing Tiers 2026

## Plan Comparison
Starter Plan costs $49 per seat per month and includes up to 25 users and 100 GB storage. Growth Plan costs $99 per seat per month with SSO and 1 TB storage. Enterprise Plan starts at $179 per seat per month with dedicated VPC deployment and 99.95% uptime SLA.

## Annual Discount
Customers committing to annual billing receive a 15% discount off monthly list prices. Nonprofit and academic institutions receive an additional 20% discount.
""",
    },
    # ===================== ENGINEERING (7 docs) =====================
    {
        "doc_id": "eng_incident_response",
        "filename": "eng_incident_response.md",
        "format": "md",
        "title": "Production Incident Response Runbook",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineer", "it", "exec", "employee"],
        "last_updated": "2026-05-04",
        "content": """# Production Incident Response Runbook

## Severity Levels and SLAs
| Severity | Definition | Initial Response SLA | Status Page Update |
| --- | --- | --- | --- |
| SEV-1 | Complete service outage or data loss | 15 minutes | Every 30 minutes |
| SEV-2 | Major feature degraded for >20% users | 30 minutes | Every 60 minutes |
| SEV-3 | Minor bug with workaround | 4 business hours | Optional |

## Escalation Path
Page the primary on-call engineer via PagerDuty service `prod-core-oncall`. If unacknowledged after 10 minutes, PagerDuty auto-escalates to the Engineering Manager.

## Postmortem Requirement
Every SEV-1 and SEV-2 incident requires a blameless postmortem published in Confluence within 48 hours of resolution.
""",
    },
    {
        "doc_id": "eng_deployment_guide",
        "filename": "eng_deployment_guide.md",
        "format": "md",
        "title": "CI/CD and Production Deployment Guide",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineer", "it", "exec", "intern"],
        "last_updated": "2026-06-11",
        "content": """# CI/CD and Production Deployment Guide

## Release Pipeline
All pull requests targeting `main` must pass unit tests, integration tests, static linting, and receive at least 2 code-owner approvals before merge.

## Canary Rollout
Production deployments roll out automatically to 5% of traffic for 20 minutes. If error rate exceeds 0.5% or p95 latency increases by more than 25%, Argo Rollouts triggers an automatic rollback.

## Deployment Freeze
Production deploys are frozen on Fridays after 2:00 PM UTC and during the last week of December unless approved by the VP of Engineering.
""",
    },
    {
        "doc_id": "eng_api_rate_limits",
        "filename": "eng_api_rate_limits.md",
        "format": "md",
        "title": "Public API Rate Limits and Error Codes",
        "department": "Engineering",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-04-22",
        "content": """# Public API Rate Limits and Error Codes

## Rate Limit Tiers
| Plan | Requests per Minute | Burst Limit |
| --- | --- | --- |
| Starter | 120 RPM | 200 |
| Growth | 600 RPM | 1,000 |
| Enterprise | 3,000 RPM | 5,000 |

## Standard Error Codes
Error code `ERR-4290` indicates rate limit exceeded; clients must honor the `Retry-After` response header. Error code `ERR-5031` indicates temporary upstream vector index maintenance.
""",
    },
    {
        "doc_id": "eng_database_architecture",
        "filename": "eng_database_architecture.docx",
        "format": "docx",
        "title": "Database Architecture and Backup Policy",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineer", "it", "exec"],
        "last_updated": "2026-07-02",
        "content": """# Database Architecture and Backup Policy

## Primary Storage
NovaCorp runs PostgreSQL 16 on AWS RDS Multi-AZ in `us-east-1` with a warm read replica in `eu-west-1`. Connection pooling is managed via PgBouncer.

## Backups and Recovery Objectives
Automated snapshots run every 6 hours with point-in-time recovery (PITR) retained for 35 days. Target Recovery Point Objective (RPO) is 5 minutes and Recovery Time Objective (RTO) is 30 minutes.
""",
    },
    {
        "doc_id": "eng_coding_standards",
        "filename": "eng_coding_standards.txt",
        "format": "txt",
        "title": "Engineering Coding Standards and Testing Policy",
        "department": "Engineering",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-03-19",
        "content": """# Engineering Coding Standards and Testing Policy

## Python Standards
All Python services target Python 3.12+ with strict type annotations validated by `mypy` and formatted with `ruff`.

## Minimum Test Coverage
New backend modules must achieve at least 85% line coverage in pytest before merging. Integration tests must never hit production databases.
""",
    },
    {
        "doc_id": "eng_security_vuln_disclosure",
        "filename": "eng_security_vuln_disclosure.md",
        "format": "md",
        "title": "Zero-Day Vulnerability Remediation Tracker",
        "department": "Engineering",
        "sensitivity": "confidential",
        "allowed_roles": ["engineer", "it", "exec"],
        "last_updated": "2026-09-14",
        "content": """# Zero-Day Vulnerability Remediation Tracker

## Remediation SLAs
Critical vulnerabilities (CVSS >= 9.0) must be patched within 24 hours. High vulnerabilities (CVSS 7.0-8.9) must be patched within 7 days. Medium vulnerabilities must be patched within 30 days.

## Internal Bug Bounty
Internal security findings reported via `#sec-triage` qualify for recognition awards up to $2,000 for Critical issues.
""",
    },
    {
        "doc_id": "eng_ai_model_governance",
        "filename": "eng_ai_model_governance.pdf",
        "format": "pdf",
        "title": "LLM and RAG Model Governance Standard",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineer", "legal", "exec", "employee"],
        "last_updated": "2026-08-20",
        "content": """# LLM and RAG Model Governance Standard

## Approved Model Providers
Production AI features may only call zero-data-retention (ZDR) endpoints from OpenAI, Anthropic, or Google Vertex AI. Sending customer PII to unapproved consumer endpoints is strictly forbidden.

## Mandatory Evaluation Gates
Every RAG pipeline change must pass automated CI evaluation with Recall@5 >= 0.85, Faithfulness >= 0.90, and a Permission Leak Rate of strictly 0.0%.
""",
    },
    # ===================== LEGAL (6 docs) =====================
    {
        "doc_id": "legal_data_retention",
        "filename": "legal_data_retention.md",
        "format": "md",
        "title": "Data Retention and Deletion Policy",
        "department": "Legal",
        "sensitivity": "internal",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-02-28",
        "content": """# Data Retention and Deletion Policy

## Retention Schedule
| Data Category | Retention Period | Disposal Method |
| --- | --- | --- |
| Customer Application Data | Active contract + 30 days | Cryptographic erasure |
| Financial & Tax Records | 7 years | Archived cold storage |
| Application Audit Logs | 365 days | Automated lifecycle purge |
| Candidate Resumes | 18 months | Secure deletion |

## GDPR and CCPA Requests
Data Subject Access Requests (DSAR) and right-to-erasure requests must be fulfilled within 30 calendar days via the Privacy Portal.
""",
    },
    {
        "doc_id": "legal_nda_guidelines",
        "filename": "legal_nda_guidelines.md",
        "format": "md",
        "title": "Mutual NDA and Contract Signing Guidelines",
        "department": "Legal",
        "sensitivity": "internal",
        "allowed_roles": FTE_ROLES,
        "last_updated": "2026-03-11",
        "content": """# Mutual NDA and Contract Signing Guidelines

## Standard Mutual NDA
Sales and Partnerships teams may use the pre-approved Standard Mutual NDA (Template `NDA-2026-V2`) without legal review if no redlines are requested.

## Redline Escalation
Any modification to indemnification, limitation of liability, or governing law clauses must be submitted to Legal via Jira queue `LEGAL-REVIEW`. Turnaround SLA is 3 business days.
""",
    },
    {
        "doc_id": "legal_open_source_policy",
        "filename": "legal_open_source_policy.txt",
        "format": "txt",
        "title": "Open Source Software Licensing Policy",
        "department": "Legal",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-18",
        "content": """# Open Source Software Licensing Policy

## Approved Permissive Licenses
MIT, Apache 2.0, BSD-2-Clause, BSD-3-Clause, and ISC licenses are pre-approved for use in NovaCorp commercial products.

## Restricted Copyleft Licenses
GPL-3.0 and AGPL-3.0 dependencies are prohibited in proprietary backend services unless an explicit written exception is granted by the General Counsel.
""",
    },
    {
        "doc_id": "legal_litigation_log",
        "filename": "legal_litigation_log.md",
        "format": "md",
        "title": "Confidential Active Litigation and Settlement Log",
        "department": "Legal",
        "sensitivity": "restricted",
        "allowed_roles": ["legal", "exec"],
        "last_updated": "2026-10-05",
        "content": """# Confidential Active Litigation and Settlement Log

## Case NOVA-2026-04 (Patent Dispute)
Patent assertion filed by ApexGrid LLC regarding distributed caching claims. Legal counsel estimates maximum settlement exposure at $1.8 million, with mediation scheduled for January 2027.

## Case NOVA-2026-09 (Vendor Contract Arbitration)
Arbitration with former data center vendor CloudVault over early termination fees of $420,000. Outside counsel recommends settling below $150,000.
""",
    },
    {
        "doc_id": "legal_ip_invention",
        "filename": "legal_ip_invention.docx",
        "format": "docx",
        "title": "Intellectual Property and Patent Bonus Program",
        "department": "Legal",
        "sensitivity": "internal",
        "allowed_roles": FTE_ROLES,
        "last_updated": "2026-04-01",
        "content": """# Intellectual Property and Patent Bonus Program

## Invention Disclosures
Employees who submit a novel invention disclosure approved by the Patent Committee receive a $3,000 award upon provisional patent filing and an additional $5,000 upon patent issuance.

## Ownership
All work-related inventions created using company resources belong to NovaCorp under the Proprietary Information and Inventions Agreement (PIIA).
""",
    },
    {
        "doc_id": "legal_compliance_soc2",
        "filename": "legal_compliance_soc2.pdf",
        "format": "pdf",
        "title": "SOC 2 Type II and ISO 27001 Compliance Summary",
        "department": "Legal",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-06-30",
        "content": """# SOC 2 Type II and ISO 27001 Compliance Summary

## Certification Status
NovaCorp maintains active SOC 2 Type II and ISO 27001:2022 certifications audited annually by Schellman. The latest clean audit report covers the period May 2025 to April 2026.

## Customer Trust Portal
Enterprise customers under NDA can download the full SOC 2 Type II report and penetration test summary from `trust.novacorp.example.com`.
""",
    },
    # ===================== IT (4 docs) =====================
    {
        "doc_id": "it_vpn_access",
        "filename": "it_vpn_access.md",
        "format": "md",
        "title": "VPN and Zero-Trust Network Access Guide",
        "department": "IT",
        "sensitivity": "internal",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-03-22",
        "content": """# VPN and Zero-Trust Network Access Guide

## WireGuard Zero-Trust Client
NovaCorp uses Tailscale Enterprise for zero-trust network access. Authenticate with Okta SSO and a hardware YubiKey; sessions automatically expire every 12 hours.

## Production Bastion Access
Direct SSH to production hosts is disabled. Engineers must request time-bound 2-hour JIT (Just-in-Time) access via `#it-access-requests` with peer approval.
""",
    },
    {
        "doc_id": "it_laptop_lifecycle",
        "filename": "it_laptop_lifecycle.md",
        "format": "md",
        "title": "Corporate Laptop Refresh and Security Policy",
        "department": "IT",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-02-09",
        "content": """# Corporate Laptop Refresh and Security Policy

## Hardware Refresh Cycle
Standard company laptops (MacBook Pro M4 or ThinkPad X1 Carbon) are eligible for a hardware refresh every 36 months.

## Mandatory Endpoint Security
Full-disk encryption (FileVault or BitLocker), CrowdStrike Falcon EDR, and automatic screen lock after 5 minutes of inactivity are enforced via MDM on every device.
""",
    },
    {
        "doc_id": "it_password_mfa",
        "filename": "it_password_mfa.txt",
        "format": "txt",
        "title": "Password Manager and MFA Standard",
        "department": "IT",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-12",
        "content": """# Password Manager and MFA Standard

## Password Requirements
All accounts must use unique passwords of at least 16 characters stored in 1Password Enterprise. SMS-based two-factor authentication is prohibited for corporate accounts.

## Hardware Security Keys
Every employee and intern is issued two FIDO2 YubiKeys (primary and backup). Lost keys must be reported to `security@novacorp.example.com` within 2 hours.
""",
    },
    {
        "doc_id": "it_helpdesk_sla",
        "filename": "it_helpdesk_sla.md",
        "format": "md",
        "title": "IT Helpdesk Support Channels and SLAs",
        "department": "IT",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-05-15",
        "content": """# IT Helpdesk Support Channels and SLAs

## Support Hours
IT Helpdesk operates Monday through Friday, 8:00 AM to 8:00 PM local hub time, with 24/7 emergency escalation for lost or stolen devices.

## Response SLAs
| Ticket Priority | Examples | First Response SLA | Resolution Target |
| --- | --- | --- | --- |
| Urgent | Account lockout, stolen laptop | 15 minutes | 2 hours |
| High | VPN outage, broken dev laptop | 1 hour | 4 hours |
| Normal | Software license request | 4 business hours | 2 business days |
""",
    },
    # ===================== UNDECLARED ACCESS RULE TEST DOC (1 doc) =====================
    {
        "doc_id": "exec_unclassified_board_memo",
        "filename": "exec_unclassified_board_memo.md",
        "format": "md",
        "title": "Draft Board Strategy Memo 2027",
        "department": "Finance",
        # Intentionally omitting sensitivity and allowed_roles to verify
        # fail-closed restrictive default behavior!
        "last_updated": "2026-11-10",
        "content": """# Draft Board Strategy Memo 2027

## IPO Timeline
Confidential draft timeline targeting an S-1 confidential filing in Q3 2027 with Morgan Stanley as lead bookrunner. Target valuation range is $1.4 billion to $1.7 billion.

## Headcount Plan
Board proposal approves expanding engineering headcount by 120 roles in 2027 while holding G&A flat.
""",
    },
]


def _write_pdf(path: Path, text: str) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    _, height = LETTER
    y = height - 0.8 * inch
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            y -= 8
            continue
        if line.startswith("# "):
            font, size = "Helvetica-Bold", 14
            line = line[2:]
        elif line.startswith("## "):
            font, size = "Helvetica-Bold", 11
            line = line[3:]
        else:
            font, size = "Helvetica", 10

        c.setFont(font, size)
        words = line.split()
        buf = ""
        for w in words:
            cand = f"{buf} {w}".strip()
            if len(cand) > 85:
                c.drawString(0.8 * inch, y, buf)
                y -= size + 4
                buf = w
            else:
                buf = cand
        if buf:
            c.drawString(0.8 * inch, y, buf)
            y -= size + 5
        if y < 0.8 * inch:
            c.showPage()
            y = height - 0.8 * inch
    c.save()


def _write_docx(path: Path, text: str) -> None:
    doc = Document()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        else:
            doc.add_paragraph(line)
    doc.save(str(path))


def generate_dataset(base_dir: Path | None = None) -> tuple[Path, Path]:
    """Create all 32 documents under data/documents/ and write data/manifest.json."""
    root = base_dir or (Path(__file__).resolve().parent / "data")
    docs_dir = root / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    for doc in DOCUMENTS:
        out_path = docs_dir / doc["filename"]
        fmt = doc["format"]
        if fmt == "pdf":
            _write_pdf(out_path, doc["content"])
        elif fmt == "docx":
            _write_docx(out_path, doc["content"])
        else:
            out_path.write_text(doc["content"].strip() + "\n", encoding="utf-8")

        meta: dict[str, Any] = {
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "title": doc["title"],
            "department": doc["department"],
            "last_updated": doc["last_updated"],
        }
        # Only include sensitivity / allowed_roles when declared
        if "sensitivity" in doc:
            meta["sensitivity"] = doc["sensitivity"]
        if "allowed_roles" in doc:
            meta["allowed_roles"] = doc["allowed_roles"]
        manifest_entries.append(meta)

    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps({"documents": manifest_entries}, indent=2),
        encoding="utf-8",
    )
    return docs_dir, manifest_path


if __name__ == "__main__":
    docs_dir, manifest_path = generate_dataset()
    print(f"Generated {len(DOCUMENTS)} company documents in {docs_dir}")
    print(f"Wrote metadata manifest to {manifest_path}")
