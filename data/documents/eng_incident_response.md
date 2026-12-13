# Production Incident Response Runbook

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
