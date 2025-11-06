#!/usr/bin/env bash
set -e

# ======================================================
# NVIDIA CUDA Setup Script
# ------------------------------------------------------
# Detects NVIDIA GPU and installs CUDA toolkit + drivers
# if not already present
# Usage: bash setup_cuda.sh
# ======================================================

echo "🔍 Checking for NVIDIA GPU..."

# Detect operating system
OS="$(uname -s)"
DISTRO=""
CUDA_VERSION="12.6"  # You can change this to your preferred version

case "${OS}" in
    Linux*)
        if [ -f /etc/os-release ]; then
            . /etc/os-release
            DISTRO=$ID
            VERSION_ID=$VERSION_ID
        fi
        ;;
    Darwin*)
        echo "❌ macOS does not support NVIDIA GPUs (Apple Silicon or Intel)"
        echo "   For ML on macOS, use MPS (Metal Performance Shaders) instead"
        exit 1
        ;;
    *)
        echo "❌ Unsupported operating system: ${OS}"
        exit 1
        ;;
esac

echo "📋 Detected OS: ${DISTRO} ${VERSION_ID}"

# Function to check if NVIDIA GPU exists
check_nvidia_gpu() {
    if lspci | grep -i nvidia > /dev/null 2>&1; then
        echo "✅ NVIDIA GPU detected:"
        lspci | grep -i nvidia
        return 0
    else
        echo "❌ No NVIDIA GPU detected on this system"
        echo "   This script will exit. CUDA is not needed."
        exit 0
    fi
}

# Function to check if nvidia-smi works
check_nvidia_smi() {
    if command -v nvidia-smi &> /dev/null; then
        echo "✅ nvidia-smi is already available"
        echo ""
        nvidia-smi
        echo ""
        return 0
    else
        echo "⚠️  nvidia-smi not found - NVIDIA drivers need to be installed"
        return 1
    fi
}

# Function to check if CUDA toolkit is installed
check_cuda_toolkit() {
    if command -v nvcc &> /dev/null; then
        echo "✅ CUDA toolkit is already installed"
        nvcc --version
        return 0
    else
        echo "⚠️  CUDA toolkit not found"
        return 1
    fi
}

# Install NVIDIA drivers for Ubuntu/Debian
install_nvidia_drivers_ubuntu() {
    echo "📦 Installing NVIDIA drivers for Ubuntu/Debian..."

    sudo apt update
    sudo apt install -y ubuntu-drivers-common

    # Detect recommended driver
    RECOMMENDED_DRIVER=$(ubuntu-drivers devices | grep recommended | awk '{print $3}')

    if [ -z "$RECOMMENDED_DRIVER" ]; then
        echo "⚠️  Could not detect recommended driver. Installing nvidia-driver-535 as default..."
        RECOMMENDED_DRIVER="nvidia-driver-535"
    fi

    echo "Installing: $RECOMMENDED_DRIVER"
    sudo apt install -y "$RECOMMENDED_DRIVER"

    echo "✅ NVIDIA drivers installed. Reboot required!"
}

# Install NVIDIA drivers for Fedora/RHEL/CentOS
install_nvidia_drivers_fedora() {
    echo "📦 Installing NVIDIA drivers for Fedora/RHEL..."

    # Enable RPM Fusion repository
    sudo dnf install -y https://download1.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm
    sudo dnf install -y https://download1.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-$(rpm -E %fedora).noarch.rpm

    # Install drivers
    sudo dnf install -y akmod-nvidia
    sudo dnf install -y xorg-x11-drv-nvidia-cuda

    echo "✅ NVIDIA drivers installed. Reboot required!"
}

# Install NVIDIA drivers for Arch Linux
install_nvidia_drivers_arch() {
    echo "📦 Installing NVIDIA drivers for Arch Linux..."

    sudo pacman -Syu --noconfirm
    sudo pacman -S --noconfirm nvidia nvidia-utils nvidia-settings

    echo "✅ NVIDIA drivers installed. Reboot required!"
}

# Install CUDA Toolkit for Ubuntu/Debian
install_cuda_toolkit_ubuntu() {
    echo "📦 Installing CUDA Toolkit ${CUDA_VERSION} for Ubuntu/Debian..."

    # Download CUDA repository pin
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    rm cuda-keyring_1.1-1_all.deb

    sudo apt update
    sudo apt install -y cuda-toolkit-12-6

    # Set up environment variables
    setup_cuda_env

    echo "✅ CUDA Toolkit installed!"
}

# Install CUDA Toolkit for Fedora/RHEL
install_cuda_toolkit_fedora() {
    echo "📦 Installing CUDA Toolkit ${CUDA_VERSION} for Fedora/RHEL..."

    sudo dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/fedora37/x86_64/cuda-fedora37.repo
    sudo dnf clean all
    sudo dnf install -y cuda-toolkit-12-6

    # Set up environment variables
    setup_cuda_env

    echo "✅ CUDA Toolkit installed!"
}

# Install CUDA Toolkit for Arch Linux
install_cuda_toolkit_arch() {
    echo "📦 Installing CUDA Toolkit for Arch Linux..."

    sudo pacman -S --noconfirm cuda

    # Set up environment variables
    setup_cuda_env

    echo "✅ CUDA Toolkit installed!"
}

# Setup CUDA environment variables
setup_cuda_env() {
    echo "🔧 Setting up CUDA environment variables..."

    CUDA_ENV_FILE="$HOME/.cuda_env"

    cat > "$CUDA_ENV_FILE" <<'EOL'
# CUDA Environment Variables
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
EOL

    # Add to .bashrc if not already there
    if ! grep -q "source.*\.cuda_env" "$HOME/.bashrc" 2>/dev/null; then
        echo "" >> "$HOME/.bashrc"
        echo "# CUDA Setup" >> "$HOME/.bashrc"
        echo "[ -f $CUDA_ENV_FILE ] && source $CUDA_ENV_FILE" >> "$HOME/.bashrc"
    fi

    # Add to .zshrc if it exists
    if [ -f "$HOME/.zshrc" ]; then
        if ! grep -q "source.*\.cuda_env" "$HOME/.zshrc" 2>/dev/null; then
            echo "" >> "$HOME/.zshrc"
            echo "# CUDA Setup" >> "$HOME/.zshrc"
            echo "[ -f $CUDA_ENV_FILE ] && source $CUDA_ENV_FILE" >> "$HOME/.zshrc"
        fi
    fi

    # Source it for current session
    source "$CUDA_ENV_FILE"

    echo "✅ CUDA environment configured!"
    echo "   Added to ~/.bashrc and ~/.zshrc (if exists)"
}

# Install cuDNN (optional but recommended for deep learning)
install_cudnn() {
    echo "📦 Installing cuDNN..."

    case "${DISTRO}" in
        ubuntu|debian)
            sudo apt install -y libcudnn8 libcudnn8-dev
            ;;
        fedora|rhel|centos)
            echo "⚠️  cuDNN installation on Fedora/RHEL requires manual download from NVIDIA"
            echo "   Visit: https://developer.nvidia.com/cudnn"
            ;;
        arch)
            yay -S --noconfirm cudnn || echo "⚠️  Install yay first, or manually install cuDNN"
            ;;
    esac

    echo "✅ cuDNN installation attempted"
}

# Main installation flow
main() {
    # Check for NVIDIA GPU
    check_nvidia_gpu

    NEEDS_REBOOT=false

    # Check if nvidia-smi works
    if ! check_nvidia_smi; then
        echo ""
        echo "🚀 Installing NVIDIA drivers..."

        case "${DISTRO}" in
            ubuntu|debian|pop)
                install_nvidia_drivers_ubuntu
                NEEDS_REBOOT=true
                ;;
            fedora|rhel|centos)
                install_nvidia_drivers_fedora
                NEEDS_REBOOT=true
                ;;
            arch|manjaro)
                install_nvidia_drivers_arch
                NEEDS_REBOOT=true
                ;;
            *)
                echo "❌ Unsupported distribution: ${DISTRO}"
                echo "   Please install NVIDIA drivers manually"
                exit 1
                ;;
        esac
    fi

    # Check if CUDA toolkit is installed
    if ! check_cuda_toolkit; then
        echo ""
        echo "🚀 Installing CUDA Toolkit..."

        case "${DISTRO}" in
            ubuntu|debian|pop)
                install_cuda_toolkit_ubuntu
                ;;
            fedora|rhel|centos)
                install_cuda_toolkit_fedora
                ;;
            arch|manjaro)
                install_cuda_toolkit_arch
                ;;
            *)
                echo "❌ Unsupported distribution for CUDA toolkit"
                exit 1
                ;;
        esac
    fi

    # Optional: Install cuDNN
    echo ""
    read -p "📦 Install cuDNN for deep learning? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        install_cudnn
    fi

    # Install Python CUDA libraries
    echo ""
    read -p "🐍 Install PyTorch with CUDA support via uv? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Installing PyTorch with CUDA 12.1 support..."
        uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        echo "✅ PyTorch installed!"
    fi

    # Final summary
    echo ""
    echo "════════════════════════════════════════"
    echo "🎉 CUDA Setup Complete!"
    echo "════════════════════════════════════════"

    if [ "$NEEDS_REBOOT" = true ]; then
        echo "⚠️  REBOOT REQUIRED to load NVIDIA drivers!"
        echo ""
        echo "After reboot, verify installation with:"
        echo "  nvidia-smi"
        echo "  nvcc --version"
        echo ""
        read -p "Reboot now? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo reboot
        fi
    else
        echo "✅ All components installed successfully!"
        echo ""
        echo "Verify installation:"
        echo "  nvidia-smi"
        echo "  nvcc --version"
        echo ""
        echo "Environment variables set in: ~/.cuda_env"
        echo "Restart your shell or run: source ~/.bashrc"
    fi
}

# Run main function
main
