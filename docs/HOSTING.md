# Put Papeer online on one server

`compose.prod.yaml` runs all of Papeer on one Linux server: web UI, API, three
workers, dispatcher, Redis, and Caddy, which gets the HTTPS certificate. Neon,
Qdrant Cloud, Supabase and R2 stay where they are.

## Which server

| | Minimum | Better |
|---|---|---|
| Memory | 8 GB with 4 GB of swap | 12 GB |
| CPU | 2 cores | 4 cores or more |
| Disk | 40 GB | 50 GB |

Measured on 2 x86 cores: everything together used 5.9 GB at its peak, and a
16-page test PDF with one scanned page was finished in 39 seconds. That run
used local stand-ins for the database, Qdrant and Prompt Guard, had no figures,
and made no Groq calls, so real papers take longer. The real Prompt Guard is
stored at twice the size of the stand-in and is loaded by two services, so
expect up to about 7 GB.

Choose a server in the **US East**: Neon is in Ohio, and each upload makes many
database calls.

| Server | Cost (December 2026) | Good to know |
|---|---|---|
| [Oracle Always Free](https://docs.oracle.com/en-us/iaas/Content/FreeTier/resourceref.htm), Arm, 2 cores, 12 GB | $0 | Needs a bank card to sign up. Creating the server can fail with "out of capacity"; idle servers can be taken back. The region is chosen once, at sign-up: pick US East (Ashburn) |
| [OVHcloud VPS-3](https://us.ovhcloud.com/vps/), x86, 6 cores, 12 GB | from $12.32 a month | The lowest price can need a one-year commitment: check before paying |

The image was tested on x86. On Arm, every package in `uv.lock` is available,
but the whole app has not been run there yet.

## Steps

Commands marked **PC** run in PowerShell in the project folder. The others run
on the server.

### 1. Create the server

- Image: **Ubuntu 24.04**.
- Oracle only: shape **VM.Standard.A1.Flex**, 2 OCPU, 12 GB; boot volume 50 GB
  or more. Download the private SSH key when it is offered.
- Open the TCP ports **80** and **443**. In Oracle: the server's subnet >
  Security List > Add Ingress Rules, source `0.0.0.0/0`.

Note its public IP address.

### 2. Get a free web address

At https://www.duckdns.org, sign in, add a name such as `my-papeer`, and set
its IP to the server's. Your address is then `my-papeer.duckdns.org`. A domain
you own works too: add an A record with the server's IP.

### 3. Tell Supabase the address

Supabase > Authentication > URL Configuration:

- Site URL: `https://my-papeer.duckdns.org`
- Redirect URLs: add `https://my-papeer.duckdns.org/` (with the final `/`)

Supabase's own email sender only writes to members of your Supabase
organization. For other people to sign up by email, set up SMTP there, or turn
on Google sign-in.

### 4. Connect and install Docker

**PC** (the user is `ubuntu` on Oracle and OVHcloud):

```powershell
ssh -i C:\path\to\your-key.key ubuntu@SERVER_IP
```

On the server:

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
git clone https://github.com/gnutan181/Papeer-Ai-Research-Paper-Assistant.git papeer
exit
```

### 5. Copy your settings

**PC**, then connect again:

```powershell
scp -i C:\path\to\your-key.key .env ubuntu@SERVER_IP:papeer/.env
ssh -i C:\path\to\your-key.key ubuntu@SERVER_IP
```

On the server:

```bash
cd papeer
chmod 600 .env
nano .env
```

Check these lines, then save with Ctrl+O, Enter, Ctrl+X:

```ini
SITE_DOMAIN=my-papeer.duckdns.org
ASSET_STORE=r2
ENABLE_IMAGE_EMBEDDINGS=false
HF_TOKEN=hf_...
```

- `ENABLE_IMAGE_EMBEDDINGS=false` saves memory. New uploads do not use that model.
- `HF_TOKEN` must belong to an account that accepted
  [Prompt Guard's licence](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M).
  A "Read" token is enough. Without it, every question and upload is refused.
- `REDIS_URL` can stay as it is; the server uses its own Redis.

### 6. Start

```bash
docker compose -f compose.prod.yaml up -d --build
docker compose -f compose.prod.yaml logs -f api worker-main
```

The first start builds the images and downloads the models, so give it time.
Wait for `Loaded local Prompt Guard` and `Models ready`, press Ctrl+C (Papeer
keeps running), and open `https://my-papeer.duckdns.org`.

Stop Papeer on your PC while the server runs. Both use the same database, and
the PC's dispatcher would send some jobs to the PC's own Redis.

## Later

| To | Run, in `papeer` |
|---|---|
| Update | `git pull && docker compose -f compose.prod.yaml up -d --build` |
| See what runs | `docker compose -f compose.prod.yaml ps` |
| Read the errors | `docker compose -f compose.prod.yaml logs --tail 100 api worker-main` |
| Stop | `docker compose -f compose.prod.yaml down` (never add `-v`: it deletes the queue and certificate) |
| Free disk space | `docker image prune -f` |

## Before you share the link

- Anyone who can sign up spends your Groq and Tavily quota. On Groq's free plan
  a few visitors can use it up. For a demo, turn off new sign-ups in Supabase
  and create the accounts yourself.
- Supabase pauses a free project after a week without activity.

## If something fails

| You see | Do |
|---|---|
| The page does not open | Check ports 80 and 443 and that the name points to the server: `nslookup my-papeer.duckdns.org`. Then read `logs caddy` |
| "Please try again" for every question | `logs api`: usually `HF_TOKEN` or the Prompt Guard licence |
| Sign-in goes to `localhost` | Step 3 |
| Uploads stay on "waiting" | `ps`: all three workers and the dispatcher must be up |
| A worker restarts again and again | Not enough memory: `free -h` and `docker stats` |
