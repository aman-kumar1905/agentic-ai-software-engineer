#!/bin/bash
# EC2 user-data bootstrap for the sandbox worker host.
# Amazon Linux 2023. Idempotent - safe to re-run manually after boot if
# you need to (e.g. `sudo bash ec2-user-data.sh`).
#
# What this does NOT do: deploy sandbox_worker's own code (no git remote
# has it yet - see deploy.md), build the execution image (needs the code
# present first), or configure IMDS hardening (that's an instance launch
# parameter, not an OS-level setting - see launch-parameters.md).
set -euo pipefail

echo "[1/6] Updating packages..."
dnf update -y

echo "[2/6] Installing Docker..."
dnf install -y docker
systemctl enable --now docker

# Sanity: confirm the Docker daemon is listening ONLY on the local unix
# socket, never a TCP port - the default AL2023 docker.socket unit does
# this already; this just fails loudly if something has changed it.
if docker context inspect default --format '{{.Endpoints.docker.Host}}' | grep -q '^tcp://'; then
    echo "FATAL: Docker is configured to listen on TCP - refusing to continue." >&2
    exit 1
fi

echo "[3/6] Creating dedicated, unprivileged OS user for the worker process itself..."
# The worker PROCESS runs as this user (separate from the non-root UID
# 1000 baked into the sandbox EXECUTION image, which is a different,
# per-container identity). Added to the 'docker' group so it can talk to
# the Docker daemon without being root - standard practice, but note this
# group membership is equivalent to root on this host (anyone who can
# talk to the Docker socket can trivially escalate), so this account must
# never be exposed to anything the worker itself receives from a client.
useradd --system --create-home --shell /usr/sbin/nologin sandboxworker || true
usermod -aG docker sandboxworker

echo "[4/6] Creating application directory..."
mkdir -p /opt/sandbox-worker
chown sandboxworker:sandboxworker /opt/sandbox-worker

echo "[5/6] Installing automatic security updates..."
dnf install -y dnf-automatic
sed -i 's/^apply_updates = no/apply_updates = yes/' /etc/dnf/automatic.conf
systemctl enable --now dnf-automatic.timer

echo "[6/6] Installing Caddy (TLS termination)..."
dnf install -y 'dnf-command(copr)' || true
dnf copr enable -y @caddy/caddy || true
dnf install -y caddy || echo "NOTE: Caddy COPR repo unavailable on this AMI - install manually per tls/Caddyfile's comments."

echo "Bootstrap complete. Next: deploy sandbox_worker's code (see deploy.md),"
echo "build the execution image (see sandbox_worker/image/), then install"
echo "the systemd unit (see systemd/sandbox-worker.service)."
