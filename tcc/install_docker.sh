#!/usr/bin/env bash
# Instala Docker Engine + Compose v2 no Ubuntu e adiciona o usuario ao grupo docker.
# Uso: bash install_docker.sh
# (o script chama sudo internamente; voce sera solicitado a digitar a senha)

set -euo pipefail

echo ">>> [1/8] Removendo wrappers/versoes antigas e fontes apt anteriores..."
sudo apt remove -y podman-docker docker-compose docker.io containerd runc 2>/dev/null || true
# Limpa qualquer docker.list incorreto de tentativas anteriores (ex: codename 'vera' do Mint).
sudo rm -f /etc/apt/sources.list.d/docker.list /etc/apt/keyrings/docker.asc

echo ">>> [2/8] Atualizando indice apt e instalando pre-requisitos..."
sudo apt update
sudo apt install -y ca-certificates curl gnupg

echo ">>> [3/8] Configurando chave GPG oficial do Docker..."
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

echo ">>> [4/8] Adicionando repositorio Docker..."
ARCH="$(dpkg --print-architecture)"
# Em Linux Mint, VERSION_CODENAME=vera mas UBUNTU_CODENAME=jammy. Docker so aceita codenames Ubuntu.
# shellcheck disable=SC1091
. /etc/os-release
CODENAME="${UBUNTU_CODENAME:-${VERSION_CODENAME}}"
echo "    -> usando codename Ubuntu: ${CODENAME}"
echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

echo ">>> [5/8] Instalando Docker Engine + Compose plugin..."
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

echo ">>> [6/8] Habilitando e iniciando o servico docker..."
sudo systemctl unmask docker 2>/dev/null || true
sudo systemctl enable --now docker

echo ">>> [7/8] Adicionando ${USER} ao grupo docker..."
sudo usermod -aG docker "${USER}"

echo ">>> [8/8] Versoes instaladas:"
docker --version
docker compose version

echo
echo "=== INSTALACAO OK ==="
echo "IMPORTANTE: para usar 'docker' sem sudo, voce precisa:"
echo "  - abrir um novo terminal, OU"
echo "  - rodar 'newgrp docker' na sessao atual"
echo
echo "Depois valide com: docker run --rm hello-world"
