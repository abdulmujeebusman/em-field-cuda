terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# Official AWS Deep Learning Base GPU AMI (Ubuntu 22.04, pre-installed NVIDIA driver + CUDA).
data "aws_ami" "dlami_ubuntu_gpu" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

data "aws_vpc" "default" {
  default = true
}

resource "aws_security_group" "cuda_bench_sg" {
  name_prefix = "cuda-t4-bench-"
  description = "SSH from operator IP only; outbound HTTPS for git clone"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH from operator CIDR only"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.allowed_ssh_cidr]
  }

  egress {
    description = "Outbound HTTPS/HTTP for GitHub and package mirrors"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Project = "em-field-cuda"
  }
}

# Cost-guarded Tesla T4 (g4dn.xlarge) one-time Spot instance:
#   1. Spot max price cap (~$0.16-$0.25/hr typical, capped at var.spot_max_price).
#   2. Hard self-termination timer via `shutdown -h +N` + shutdown_behavior = "terminate".
#   3. Root gp3 volume deleted automatically on termination (zero leftover storage cost).
#   4. No Elastic IP, NAT Gateway, or persistent network charges.
resource "aws_instance" "t4_bench" {
  ami                         = data.aws_ami.dlami_ubuntu_gpu.id
  instance_type               = var.instance_type
  key_name                    = var.key_name
  vpc_security_group_ids      = [aws_security_group.cuda_bench_sg.id]
  associate_public_ip_address = true

  instance_initiated_shutdown_behavior = "terminate"

  instance_market_options {
    market_type = "spot"

    spot_options {
      max_price                      = var.spot_max_price
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
    }
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = 50
    delete_on_termination = true
  }

  user_data = templatefile("${path.module}/user_data.sh", {
    auto_terminate_minutes = var.auto_terminate_minutes
    repo_url               = var.repo_url
  })

  tags = {
    Name    = "em-field-cuda-t4-bench"
    Project = "em-field-cuda"
  }
}
