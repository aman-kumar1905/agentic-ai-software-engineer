# Deploying the Worker Code

`sandbox_worker/` is not committed or pushed anywhere yet (by design -
Stage 2A/2B explicitly forbid it). So the first deploy is a manual copy,
not a `git pull`. Pick one:

## Option A - SCP (simplest, needs the SSH inbound rule)

From your local machine, with the repo checked out:

```bash
scp -i <your-key>.pem -r sandbox_worker ec2-user@<instance-public-ip>:/tmp/sandbox_worker
ssh -i <your-key>.pem ec2-user@<instance-public-ip> \
  "sudo mv /tmp/sandbox_worker/* /opt/sandbox-worker/ && sudo chown -R sandboxworker:sandboxworker /opt/sandbox-worker"
```

## Option B - SSM Session Manager + S3 (no SSH port open at all)

Stronger posture, more setup. Zip the code, upload to a private S3
bucket, and use SSM (which needs no inbound port, only an outbound HTTPS
connection the instance already has) to pull it down.

```bash
zip -r sandbox_worker.zip sandbox_worker
aws s3 cp sandbox_worker.zip s3://<a-private-bucket-you-own>/sandbox_worker.zip

# Requires attaching a minimal IAM role to the instance, scoped to
# exactly s3:GetObject on this one bucket/key - the one deliberate
# exception to "no IAM role" in launch-parameters.md, only if you choose
# this path.
aws ssm send-command \
  --instance-ids <instance-id> \
  --document-name "AWS-RunShellScript" \
  --parameters commands='[
    "aws s3 cp s3://<bucket>/sandbox_worker.zip /tmp/sandbox_worker.zip",
    "unzip -o /tmp/sandbox_worker.zip -d /opt/",
    "chown -R sandboxworker:sandboxworker /opt/sandbox-worker"
  ]'
```

## After either option

```bash
# Build the execution image (on the host):
cd /opt/sandbox-worker
sudo docker build -t sandbox-worker-exec:latest image/
sudo docker inspect --format='{{.Id}}' sandbox-worker-exec:latest
# Record this digest - see systemd/env.example for pinning it.

# Install worker Python dependencies:
sudo python3 -m venv /opt/sandbox-worker/venv
sudo /opt/sandbox-worker/venv/bin/pip install -r /opt/sandbox-worker/requirements.txt
```

Then proceed to `systemd/sandbox-worker.service`.
