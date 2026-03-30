"""
Script to reconstruct .env file from environment variables.
For use with GitHub Secrets - set secrets in repo settings, then run this after cloning.
"""
import os

env_content = f"""# Supabase Configuration
SUPABASE_URL={os.getenv('SUPABASE_URL', '')}
SUPABASE_SERVICE_ROLE_KEY={os.getenv('SUPABASE_SERVICE_ROLE_KEY', '')}

# Kaggle API Credentials
KAGGLE_USERNAME={os.getenv('KAGGLE_USERNAME', '')}
KAGGLE_KEY={os.getenv('KAGGLE_KEY', '')}

# Optional: Socket.IO CORS origins
SOCKETIO_CORS=http://localhost:3000,http://localhost:5173
"""

with open('.env', 'w') as f:
    f.write(env_content)

print('.env file created from environment variables!')
