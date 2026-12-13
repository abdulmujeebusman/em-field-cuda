output "instance_id" {
  description = "EC2 Spot instance ID"
  value       = aws_instance.t4_bench.id
}

output "public_ip" {
  description = "Public IPv4 address of the T4 benchmark instance"
  value       = aws_instance.t4_bench.public_ip
}

output "ssh_command" {
  description = "SSH command to monitor benchmark progress"
  value       = "ssh ubuntu@${aws_instance.t4_bench.public_ip}"
}

output "fetch_results_command" {
  description = "SCP command to copy CSV benchmark results back before auto-termination"
  value       = "scp ubuntu@${aws_instance.t4_bench.public_ip}:~/em-field-cuda/results/*.csv results/"
}

output "safety_note" {
  description = "Billing safety reminder"
  value       = "Instance auto-terminates after ${var.auto_terminate_minutes} minutes; still run 'terraform destroy' as soon as you copy results."
}
