# Sandbox Worker Infrastructure (Stage 2B)

Configuration artifacts for deploying `sandbox_worker/` to a dedicated
AWS EC2 host. **Nothing in this directory has been applied to AWS.**
These are plain files for you to review and apply yourself via the
AWS Console or AWS CLI, once the Phase 1 account check clears.

## Order of operations

1. **Phase 1 (you, in the AWS Console)** — verify Free Tier / credits /
   pricing. See the walkthrough given in chat. Do not proceed past this
   step if there is no usable allowance.
2. **`launch-parameters.md`** — exact instance type, AMI, IMDS, EBS,
   and IAM settings to use when launching the instance (Console or CLI,
   your choice - both are documented).
3. **`security-group.md`** — the exact inbound/outbound rules to create
   before the instance is reachable from anywhere.
4. **Launch the instance** using `ec2-user-data.sh` as its user-data (or
   run it manually after boot - it's idempotent either way).
5. **Deploy the code** — `deploy.md` documents how to get
   `sandbox_worker/` onto the host (no git remote has this code yet, so
   this is a manual copy step for now).
6. **`systemd/sandbox-worker.service`** + **`systemd/env.example`** —
   install these to run the worker as a supervised, auto-restarting
   service.
7. **`tls/Caddyfile`** — TLS termination in front of the worker via
   Caddy's automatic Let's Encrypt.
8. **`verification-checklist.md`** — the exact commands to run against
   the live host, matching Stage 2B's Phase 3/6/7/8 requirements. Paste
   the output back into this conversation - I'll analyze the real
   results, not simulate them.

## What is intentionally NOT here

- No AWS credentials, no `.pem` key, no real secret value anywhere in
  this directory - every placeholder is literally a placeholder.
- No Terraform/CDK/CloudFormation - the account/region/instance-type
  choices depend on your Phase 1 findings, so these are plain,
  reviewable shell/config files rather than an automated apply step.
- No changes to `backend/`, `render.yaml`, or anything already committed.
