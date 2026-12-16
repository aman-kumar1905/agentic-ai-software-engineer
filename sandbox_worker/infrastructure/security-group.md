# Security Group

Create one dedicated security group for this instance - do not reuse or
extend an existing one. Nothing here has been created in AWS.

## Inbound rules

| Port | Protocol | Source | Purpose |
|---|---|---|---|
| 443 | TCP | `0.0.0.0/0` (or Render's published outbound IP range, if you find one and want to narrow it) | HTTPS to the worker API (via the Caddy TLS proxy - see `tls/Caddyfile`) |
| 22 | TCP | **Your own IP only** (`<your-ip>/32`) | SSH, only if you're using the SSH-based deploy path in `deploy.md`. Omit this rule entirely if you go the SSM-only route. |

Nothing else is inbound. Specifically **not** open: 2375/2376 (Docker's
remote API), 8080/the worker's raw HTTP port (only reachable via Caddy
on 443, not directly).

## Outbound rules

Leave the default (all outbound allowed) for the **instance itself** -
it needs outbound HTTPS to pull the Docker base image and OS packages,
and (if you use it) Let's Encrypt's ACME endpoint for the TLS
certificate. This is the **host's** outbound access, separate from and
unrelated to sandbox containers, which get `--network=none` and have no
outbound access at all regardless of this security group.

## CLI

All commands target `--region ap-south-1`. Find your default VPC id
first with `aws ec2 describe-vpcs --region ap-south-1 --filters
"Name=isDefault,Values=true" --query "Vpcs[0].VpcId" --output text` -
the default VPC is sufficient, no need to create a new one.

```bash
aws ec2 create-security-group \
  --region ap-south-1 \
  --group-name sandbox-worker-sg \
  --description "Sandbox worker: HTTPS in, restricted SSH, default egress" \
  --vpc-id <your-default-vpc-id>

aws ec2 authorize-security-group-ingress \
  --region ap-south-1 \
  --group-id <sg-id> --protocol tcp --port 443 --cidr 0.0.0.0/0

# Only if using SSH for the initial deploy:
aws ec2 authorize-security-group-ingress \
  --region ap-south-1 \
  --group-id <sg-id> --protocol tcp --port 22 --cidr <your-ip>/32
```
