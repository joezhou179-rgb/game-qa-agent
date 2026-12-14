# 本机测试库环境变量设置模板（切勿把真实密码提交到 Git 或分享给他人）
# 在 PowerShell 里按需填好并执行：
#   . .\hooks\set_env_template.ps1

$env:QA_DB_HOST = "192.168.x.x"        # 仅填写测试服内网 MySQL IP（同时加到 config.json -> safety.allowed_db_hosts）
$env:QA_DB_PORT = "3306"
$env:QA_DB_USER = "your_db_user"
$env:QA_DB_PASSWORD = "your_db_password"
$env:QA_DB_NAME = "game"

# 如果改完库需要顺手清测试服 Redis，再取消下面注释（同时把 IP 加到 safety.allowed_redis_hosts）：
# $env:QA_REDIS_HOST = "192.168.x.x"
# $env:QA_REDIS_PORT = "6379"
# $env:QA_REDIS_PASSWORD = ""
# $env:QA_REDIS_DB = "0"
