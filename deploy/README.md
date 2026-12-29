# Deploy React on Vercel and TD-BERT on Oracle

Vercel builds the React app from `frontend/`. React sends HTTPS requests directly to `backend.server:app` on Oracle, where FastAPI runs the model on CPU. The [local workflow](../README.md#run-react-and-fastapi-locally) runs React on Vite and FastAPI on port 8000. Vite proxies API requests, and the local React page accepts a checkpoint path.

## 1. Export a model on the training machine

From the repository root with the Python environment active, choose a trusted checkpoint you already have. The command below exports Sarcasm Best. Change the checkpoint path to deploy another trained variant.

```powershell
python -m src.run export-model --checkpoint outputs/models/all_domains/sarcasm/best_model.pt --output outputs/models/deployment-bundle
```

The bundle contains `model.safetensors`, `model_config.json`, and directories for the encoder config and tokenizer. It excludes optimizer state. Check it locally by pasting `outputs/models/deployment-bundle` into the website's **Model path** field.

## 2. Prepare the Oracle VM

Choose an Always Free-eligible Ampere A1 instance in your home region, with a Linux ARM64 image and Python 3.11–3.13. Verify that the shape, OCPU and memory allocations, and storage are within your account's free allowance. Capacity and idle reclamation can affect availability. [Oracle Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

Put the application checkout in `/opt/tdbert` on the VM and securely copy the exported bundle to `/opt/tdbert/models/tdbert-inference`. Give the `tdbert` service account read access to both. The website does not need the training datasets for inference.

```bash
cd /opt/tdbert
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Create the `tdbert` system user if it does not exist. Copy `deploy/tdbert.env.example` to `/etc/tdbert.env`, then set `TDBERT_ALLOWED_ORIGINS` to your exact Vercel frontend URL, without a trailing slash. Multiple frontend origins can be comma-separated. The service loads the configured bundle during startup and uses a single worker.

```bash
sudo install -m 644 deploy/tdbert.service /etc/systemd/system/tdbert.service
sudo systemctl daemon-reload
sudo systemctl enable --now tdbert
curl --fail http://127.0.0.1:8000/api/health
```

The health response should show `"ready": true`. Use `sudo journalctl -u tdbert -n 100` if startup fails. The production service accepts an exported bundle. It does not offer an HTTP endpoint that loads arbitrary paths.

## 3. Set up HTTPS

Point an API hostname at your Oracle VM and allow inbound HTTP and HTTPS in its network and host firewalls. Keep Uvicorn on loopback. Install Caddy, place the example Caddyfile at `/etc/caddy/Caddyfile`, substitute your hostname, then reload Caddy. [Caddy official installation guide](https://caddyserver.com/docs/install) · [Caddy reverse proxy guide](https://caddyserver.com/docs/quick-starts/reverse-proxy)

## 4. Deploy the frontend on Vercel

Create a Vercel project from the deployment branch, set the **Root Directory** to `frontend`, and use the **Vite** preset. The build command is `npm run build`, and the output directory is `dist`. Set `VITE_API_BASE_URL` to your HTTPS API origin, for example `https://api.example.com`, and deploy. This variable is a public URL. [Vite on Vercel](https://vercel.com/docs/frameworks/frontend/vite)

When the deployed frontend origin changes, update `TDBERT_ALLOWED_ORIGINS` on Oracle and restart `tdbert`. Configure each origin you intend to use. [FastAPI CORS documentation](https://fastapi.tiangolo.com/tutorial/cors/)

Open the deployed site, enter a sentence with two targets, and check both predictions. Measure peak memory and response time before sharing the site broadly. The API collects overlapping requests for up to 75 milliseconds, then runs up to 10 sentences in one model pass. Requests beyond the pending limit receive a retryable `503` response.
