# EC2 Launch Parameters

Region: **ap-south-1 (Mumbai)** for every command below. `<VERIFY>`
placeholders must come from your own account's console before you launch
anything - see `PHASE1-FINDINGS.md` for what to check and how.

## Instance

| Setting | Value | Notes |
|---|---|---|
| Instance type | `t4g.micro` (ARM64) if the EC2 launch wizard in ap-south-1 labels it "Free tier eligible" for your account; otherwise `t3.micro` | Accounts created on/after 2025-07-15 get a newer "Free Plan" that lists `t3.micro`, `t3.small`, `t4g.micro`, `t4g.small` as eligible for 6 months / up to $200 credit - **not** the older 12-month/750-hour t2.micro model. Confirm which applies to you in the console; do not assume. |
| AMI | **Do not hardcode an AMI ID** - they rotate as AWS patches the image. Resolve the current one at launch time via the AWS-maintained SSM public parameter (works identically for Console or CLI): `/aws/service/ami-amazon-linux-2023/al2023-ami-kernel-default-arm64` (for t4g) or `.../al2023-ami-kernel-default-x86_64` (for t3) | This is AWS's own recommended pattern specifically so this doc never goes stale |
| EBS volume | 12 GB `gp3`, delete-on-termination = true | Free Tier (both the legacy and current "Free Plan" structures) has historically included some EBS allowance - check the same Free Tier console page for your current gp3 allowance before assuming $0 |
| Key pair | Create one dedicated to this instance, download the `.pem`, `chmod 400` it locally, **only if** you choose the SSH deploy path in `deploy.md` | Free - a key pair itself costs nothing |
| Elastic IP | **Do not allocate one.** Use the auto-assigned public IPv4 that comes with the instance at launch (`Auto-assign public IP: Enable` in the subnet/instance settings). A *separate, reserved* Elastic IP that isn't actively associated to a running instance is billed even when unused - avoid that trap entirely by never allocating a standalone EIP for this project | The $0.005/hour public IPv4 charge applies either way (confirmed current AWS-wide rate, Feb 2024 pricing change) - this part isn't avoidable given the approved "public HTTPS endpoint" architecture, but a *dedicated* EIP has no benefit here over the default assigned address, so don't create one |

## IMDS (mandatory hardening - set at launch, not in user-data)

Console: EC2 → Launch Instance → **Advanced details** → **Metadata
accessible** = Enabled, **IMDSv2** = **Required**,
**Metadata token response hop limit** = **1**.

CLI equivalent - note `--region ap-south-1` on every command in this project:

```bash
AMI_ID=$(aws ssm get-parameters --region ap-south-1 \
  --names /aws/service/ami-amazon-linux-2023/al2023-ami-kernel-default-arm64 \
  --query "Parameters[0].Value" --output text)
# Use ...-x86_64 instead if you're on t3.micro, not t4g.micro.

aws ec2 run-instances \
  --region ap-south-1 \
  --image-id "$AMI_ID" \
  --instance-type t4g.micro \
  --key-name <your-key-pair> \
  --security-group-ids <sg-id-from-security-group.md> \
  --subnet-id <a-public-subnet-in-your-default-ap-south-1-vpc> \
  --associate-public-ip-address \
  --metadata-options "HttpTokens=required,HttpPutResponseHopLimit=1,HttpEndpoint=enabled" \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":12,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --user-data file://sandbox_worker/infrastructure/ec2-user-data.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=sandbox-worker-demo}]'
```

If the instance already exists, apply the same IMDS hardening after the fact:

```bash
aws ec2 modify-instance-metadata-options \
  --region ap-south-1 \
  --instance-id <instance-id> \
  --http-tokens required \
  --http-put-response-hop-limit 1 \
  --http-endpoint enabled
```

**Verification command (run on the host after boot)** - confirms IMDSv1
(the unauthenticated GET) is actually rejected:

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://169.254.169.254/latest/meta-data/ --max-time 2
# Expect 401 (IMDSv2 required, no token supplied) - NOT 200.
```

## IAM role

**None.** Do not attach an instance profile. The worker needs no AWS
API access to do its job (receive HTTPS, run Docker, respond). If you
later choose the SSM+S3 deploy path in `deploy.md`, that is the one
deliberate exception - a role scoped to exactly
`s3:GetObject` on one bucket/key, nothing broader, and only then.

## Networking

- Public subnet in the **default VPC in ap-south-1** is sufficient - no
  need to create a new VPC, no NAT Gateway (NAT Gateways cost a real
  hourly rate plus per-GB processing and are not needed here - the
  instance itself gets a direct public IP).
- No Elastic Load Balancer - unnecessary for one instance serving one
  endpoint, and ALB/NLB both have their own hourly cost.
- Security group: see `security-group.md` - created and attached before
  the instance is reachable from anywhere.

## Minimum resource list for this project (nothing beyond this)

1. One EC2 instance (t4g.micro or t3.micro)
2. One EBS gp3 volume, 12 GB, attached to that instance (not standalone)
3. One security group
4. One key pair (only if using the SSH deploy path) - free either way
5. The instance's own auto-assigned public IPv4 - no separate Elastic IP
6. (Optional, only for the SSM+S3 deploy path) one small private S3
   bucket + one minimal IAM role scoped to it

Nothing else - no VPC, no NAT Gateway, no load balancer, no RDS, no
additional EBS volumes, no additional Elastic IPs.
