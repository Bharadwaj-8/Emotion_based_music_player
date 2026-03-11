# auth_spotify.py
import os
import sys
import webbrowser
from urllib.parse import urlparse, parse_qs

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from webapp.spotify_integration.spotify_client import SpotifyClient

print("=" * 60)
print("Spotify Authentication Helper")
print("=" * 60)

# Initialize client
client = SpotifyClient()

# Check if already authenticated
if client.is_authenticated():
    print("✅ Already authenticated!")
    user = client.get_user_info()
    if user:
        print(f"Connected as: {user['display_name']}")
       # print(f"Email: {user['email']}")
else:
    print("\n📋 Step 1: Getting authorization URL...")
    auth_url = client.get_authorization_url()
    
    if not auth_url:
        print("❌ Failed to get authorization URL. Check your credentials.")
        print("\nYour config/spotify_config.yaml should look like:")
        print("""
spotify:
  client_id: "0a38186fc83e45c7a9fc51bc35aab035"
  client_secret: "6b2ae26c6c794ee5ba61811b68b077c1" 
  redirect_uri: "http://127.0.0.1:5000/callback"
  scope: "user-read-playback-state user-modify-playback-state playlist-read-private playlist-modify-public"
        """)
        sys.exit(1)
    
    print(f"✅ Authorization URL generated")
    print(f"\n📋 Step 2: Opening browser...")
    webbrowser.open(auth_url)
    
    print("\n" + "=" * 60)
    print("ACTION REQUIRED:")
    print("1. Log in to Spotify in your browser")
    print("2. Click 'Agree' to authorize the app")
    print("3. You'll be redirected to a URL starting with:", client.redirect_uri)
    print("4. COPY THE ENTIRE URL from your browser's address bar")
    print("5. Paste it below")
    print("=" * 60 + "\n")
    
    callback_url = input("Paste the callback URL: ").strip()
    
    print("\n📋 Step 3: Processing authorization...")
    # Extract code from callback URL
    if 'code=' in callback_url:
        parsed = urlparse(callback_url)
        params = parse_qs(parsed.query)
        code = params.get('code', [None])[0]
        
        if code:
            if client.handle_callback(code):
                print("✅ Authentication successful!")
                print("✅ Token cached in .spotify_cache")
                
                # Get user info
                user = client.get_user_info()
                if user:
                    print(f"\nConnected as: {user['display_name']}")
                    
                    email = user.get('email', 'Not available')
                    
                    print(f"Email: {email}")
                    print(f"Account type: {user.get('product', 'unknown')}")
                print("\n✅ You can now run: python run.py --test-spotify")
            else:
                print("❌ Authentication failed")
        else:
            print("❌ No code found in URL")
    else:
        print("❌ Invalid callback URL - no 'code=' parameter found")
        print("Make sure you copy the ENTIRE URL after being redirected")