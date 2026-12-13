variable "aws_region" {
  description = "AWS region for the g4dn.xlarge Tesla T4 Spot benchmark"
  type        = string
  default     = "us-east-1"
}

variable "instance_type" {
  description = "EC2 GPU instance type (g4dn.xlarge = 1x NVIDIA Tesla T4, sm_75)"
  type        = string
  default     = "g4dn.xlarge"
}

variable "key_name" {
  description = "Existing EC2 SSH key pair name"
  type        = string
}

variable "allowed_ssh_cidr" {
  description = "Your public IP in /32 CIDR notation (e.g. 203.0.113.10/32) for SSH"
  type        = string

  validation {
    condition     = var.allowed_ssh_cidr != "0.0.0.0/0" && can(cidrhost(var.allowed_ssh_cidr, 0))
    error_message = "allowed_ssh_cidr must be a valid CIDR block and must not be open to 0.0.0.0/0."
  }
}

variable "spot_max_price" {
  description = "Maximum hourly USD Spot price cap for g4dn.xlarge"
  type        = string
  default     = "0.30"
}

variable "auto_terminate_minutes" {
  description = "Hard dead-man timer (minutes) after which the instance shuts down and self-terminates"
  type        = number
  default     = 25

  validation {
    condition     = var.auto_terminate_minutes >= 5 && var.auto_terminate_minutes <= 120
    error_message = "auto_terminate_minutes must be between 5 and 120 minutes."
  }
}

variable "repo_url" {
  description = "Public Git repository to clone and benchmark on boot"
  type        = string
  default     = "https://github.com/abdulmujeebusman/em-field-cuda.git"
}
