#!/usr/bin/env bash
# Start ngrok tunnel for Twilio WhatsApp webhook testing
# Called by: ./scripts/start_tunnel.sh [port]
# Reads: ngrok config (auth token)
# Writes: /tmp/ngrok_url_<port>.txt, /tmp/ngrok.log
# No existing file serves this purpose

set -euo pipefail

PORT="${1:-8000}"
NGROK_URL_FILE="/tmp/ngrok_url_${PORT}.txt"

echo "Starting ngrok tunnel for port ${PORT}..."

pkill -f "ngrok http ${PORT}" 2>/dev/null || true

ngrok http "${PORT}" --log=stdout > /tmp/ngrok.log 2>&1 &
NGROK_PID=$!

echo "Waiting for ngrok to start..."
for i in {1..30}; do
    if curl -s http://localhost:4040/api/tunnels 2>/dev/null | grep -q "public_url"; then
        break
    fi
    sleep 1
done

PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels | python3 -c "
import sys, json
data = json.load(sys.stdin)
for t in data['tunnels']:
    if t['proto'] == 'https':
        print(t['public_url'])
        break
")

if [[ -z "${PUBLIC_URL}" ]]; then
    echo "✗ Failed to get ngrok URL"
    kill ${NGROK_PID} 2>/dev/null || true
    exit 1
fi

echo "${PUBLIC_URL}" > "${NGROK_URL_FILE}"
echo "✓ Ngrok tunnel active: ${PUBLIC_URL}"
echo "✓ Webhook URL for Twilio: ${PUBLIC_URL}/whatsapp"
echo ""
echo "Update Twilio WhatsApp sandbox webhook to: ${PUBLIC_URL}/whatsapp"
echo "Or set TWILIO_WEBHOOK_URL=${PUBLIC_URL}/whatsapp in .env"
echo ""
echo "Ngrok PID: ${NGROK_PID} (kill with: kill ${NGROK_PID})"
echo "Web UI: http://localhost:4040"
echo "URL saved to: ${NGROK_URL_FILE}"

wait ${NGROK_PID}