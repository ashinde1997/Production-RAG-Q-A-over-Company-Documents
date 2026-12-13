# Public API Rate Limits and Error Codes

## Rate Limit Tiers
| Plan | Requests per Minute | Burst Limit |
| --- | --- | --- |
| Starter | 120 RPM | 200 |
| Growth | 600 RPM | 1,000 |
| Enterprise | 3,000 RPM | 5,000 |

## Standard Error Codes
Error code `ERR-4290` indicates rate limit exceeded; clients must honor the `Retry-After` response header. Error code `ERR-5031` indicates temporary upstream vector index maintenance.
