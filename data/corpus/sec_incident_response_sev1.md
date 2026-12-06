# SEV-1 Security Incident Response Runbook (SEC-POL-055)

## Severity Classification and Triage SLA
A `SEV-1` security incident covers confirmed unauthorized access to production customer data, active ransomware/cryptomining execution, leaked production KMS/root credentials, or remote code execution (RCE) on internet-facing infrastructure.
- **Detection-to-Triage SLA:** On-call Security Engineer must acknowledge and begin triage within `15 minutes` (`MTTA <= 15m`).
- Immediately assign an **Incident Commander (IC)** who owns coordination, communications, and timeline logging, separate from technical responders performing containment.

## Containment vs. Evidence Preservation
Do NOT immediately `kubectl delete pod` or terminate a compromised VM before preserving volatile forensic state—doing so destroys memory artifacts, network socket tables, and container filesystem layers needed for root-cause analysis:
1. Isolate the host/pod first using a quarantine `NetworkPolicy` (deny-all ingress/egress except forensic collector) or security group isolation.
2. Capture an EBS volume snapshot and memory dump / container checkpoint (`crictl` or `gcore`) into the locked forensics bucket.
3. Rotate any IAM credentials, OIDC tokens, or database secrets (`AWSPREVIOUS` immediate revocation) accessible to the compromised workload.

## Regulatory Notification and Postmortem
- Legal Counsel and Executive Leadership must be briefed within `4 hours` of confirmed data exposure.
- Draft external customer breach notifications undergo legal review within `24 hours`, strictly respecting the **GDPR 72-hour** statutory reporting ceiling.
- Every `SEV-1` incident requires a **blameless postmortem** published within `5 business days` containing root cause, timeline, detection gaps, and tracked remediation tickets.
