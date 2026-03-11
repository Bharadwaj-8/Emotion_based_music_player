"""
Spotify API client for music playback
"""

import os
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv
import yaml
import webbrowser
from urllib.parse import urlparse, parse_qs

load_dotenv()

class SpotifyClient:
    """Spotify API client for music playback"""
    
    def __init__(self, config_path='config/spotify_config.yaml'):
        """Initialize Spotify client"""
        # Load config
        try:
            with open(config_path, 'r') as f:
                full_config = yaml.safe_load(f)
                if not full_config or 'spotify' not in full_config:
                    raise ValueError("Missing 'spotify' section in config file")
                self.config = full_config['spotify']
                self.playlists = full_config.get('playlists', {})
        except FileNotFoundError:
            print(f"❌ Config file not found: {config_path}")
            self.config = {}
            self.playlists = {}
        except yaml.YAMLError as e:
            print(f"❌ Error parsing config file: {e}")
            self.config = {}
            self.playlists = {}
        
        # Get credentials (config takes priority)
        self.client_id = self.config.get('client_id', os.getenv('SPOTIFY_CLIENT_ID', ''))
        self.client_secret = self.config.get('client_secret', os.getenv('SPOTIFY_CLIENT_SECRET', ''))
        self.redirect_uri = self.config.get('redirect_uri', os.getenv('SPOTIFY_REDIRECT_URI', 'http://localhost:8888/callback'))
        self.scope = self.config.get('scope', 'user-read-playback-state user-modify-playback-state playlist-read-private playlist-modify-public')
        
        # Check if credentials are configured
        if not self.client_id or self.client_id in ['your_client_id_here', 'key', '']:
            print("⚠️  Spotify credentials not configured!")
            print("Please set your Spotify credentials in config/spotify_config.yaml")
            print("Get them from: https://developer.spotify.com/dashboard")
        
        self.sp = None
        self.auth_manager = None
        self.token_info = None
        
        # Try to authenticate automatically
        self.authenticate()
    
    def authenticate(self):
        """Authenticate with Spotify using stored credentials"""
        if not self.client_id or self.client_id in ['your_client_id_here', 'key', '']:
            return False
        
        try:
            self.auth_manager = SpotifyOAuth(
                client_id=self.client_id,
                client_secret=self.client_secret,
                redirect_uri=self.redirect_uri,
                scope=self.scope,
                cache_path='.spotify_cache',
                show_dialog=False
            )
            
            # Try to get cached token
            self.token_info = self.auth_manager.get_cached_token()
            
            if self.token_info:
                self.sp = spotipy.Spotify(auth_manager=self.auth_manager)
                print("✅ Spotify authentication successful (cached)")
                return True
            else:
                print("⚠️  No cached token found. Use get_authorization_url() to authenticate")
                return False
                
        except Exception as e:
            print(f"❌ Spotify authentication error: {e}")
            return False
    
    def get_authorization_url(self):
        """Get Spotify authorization URL"""
        if not self.client_id or self.client_id in ['your_client_id_here', 'key', '']:
            print("❌ Spotify client ID not configured")
            return None
        
        try:
            self.auth_manager = SpotifyOAuth(
                client_id=self.client_id,
                client_secret=self.client_secret,
                redirect_uri=self.redirect_uri,
                scope=self.scope,
                show_dialog=True,
                cache_path='.spotify_cache'
            )
            
            return self.auth_manager.get_authorize_url()
            
        except Exception as e:
            print(f"❌ Error getting authorization URL: {e}")
            return None
    
    def handle_callback(self, code):
        """Handle OAuth callback"""
        try:
            if not self.auth_manager:
                self.auth_manager = SpotifyOAuth(
                    client_id=self.client_id,
                    client_secret=self.client_secret,
                    redirect_uri=self.redirect_uri,
                    scope=self.scope,
                    cache_path='.spotify_cache'
                )
            
            self.token_info = self.auth_manager.get_access_token(code)
            self.sp = spotipy.Spotify(auth_manager=self.auth_manager)
            print("✅ Successfully connected to Spotify!")
            return True
        except Exception as e:
            print(f"❌ Spotify auth error: {e}")
            return False
    
    def is_authenticated(self):
        """Check if authenticated"""
        return self.sp is not None
    
    def get_user_info(self):
        """Get current user information"""
        if not self.is_authenticated():
            print("Not authenticated with Spotify")
            return None
        
        try:
            return self.sp.current_user()
        except Exception as e:
            print(f"Error getting user info: {e}")
            return None
    
    def get_user_playlists(self, limit=20):
        """Get user's playlists"""
        if not self.is_authenticated():
            return []
        
        try:
            results = self.sp.current_user_playlists(limit=limit)
            return results['items']
        except Exception as e:
            print(f"Error getting playlists: {e}")
            return []
    
    def search_songs_by_emotion(self, emotion, limit=20):
        """
        Search for songs based on emotion
        
        FIXED: Proper limit handling (1-50 range)
        """
        if not self.is_authenticated():
            return []
        
        # Map emotions to search queries
        emotion_queries = {
            'happy': ['happy', 'upbeat', 'joy', 'celebration'],
            'sad': ['sad', 'melancholy', 'cry', 'heartbreak'],
            'angry': ['angry', 'rage', 'metal', 'rock'],
            'neutral': ['chill', 'ambient', 'relax', 'calm'],
            'surprised': ['surprise', 'exciting', 'epic'],
            'fear': ['dark', 'scary', 'suspense']
        }
        
        queries = emotion_queries.get(emotion.lower(), ['pop'])
        track_uris = []
        
        try:
            # FIX: Ensure limit is at least 1 and not more than 50
            per_query_limit = max(1, min(50, limit // len(queries)))
            
            for query in queries[:3]:  # Try first 3 queries
                results = self.sp.search(q=query, type='track', limit=per_query_limit)
                for track in results['tracks']['items']:
                    if track['uri'] not in track_uris:
                        track_uris.append(track['uri'])
            
            return track_uris[:limit]
            
        except Exception as e:
            print(f"Error searching songs: {e}")
            return []
    
    def get_recommendations_by_emotion(self, emotion, limit=20):
        """
        Get recommendations based on emotion
        
        FIXED: Better error handling and fallback
        """
        if not self.is_authenticated():
            return []
        
        # Map emotions to seed genres and audio features
        emotion_params = {
            'happy': {
                'seed_genres': 'pop,dance',
                'target_valence': 0.8,
                'target_energy': 0.7
            },
            'sad': {
                'seed_genres': 'acoustic,blues',
                'target_valence': 0.2,
                'target_energy': 0.3
            },
            'angry': {
                'seed_genres': 'rock,metal',
                'target_valence': 0.3,
                'target_energy': 0.9
            },
            'neutral': {
                'seed_genres': 'chill,ambient',
                'target_valence': 0.5,
                'target_energy': 0.4
            }
        }
        
        params = emotion_params.get(emotion.lower(), emotion_params['neutral'])
        
        try:
            # FIX: Ensure limit is valid (1-100)
            valid_limit = max(1, min(100, limit))
            
            results = self.sp.recommendations(
                seed_genres=params['seed_genres'].split(','),
                limit=valid_limit,
                target_valence=params['target_valence'],
                target_energy=params['target_energy']
            )
            
            return [track['uri'] for track in results['tracks']]
            
        except Exception as e:
            print(f"Error getting recommendations: {e}")
            # Fallback to search
            print("Falling back to search...")
            return self.search_songs_by_emotion(emotion, limit)
    
    def create_emotion_playlist(self, emotion, track_uris=None):
        """
        Create a playlist for detected emotion
        
        FIXED: Better error handling
        """
        if not self.is_authenticated():
            print("Not authenticated with Spotify")
            return None
        
        try:
            user = self.get_user_info()
            if not user:
                print("Could not get user info")
                return None
            
            user_id = user['id']
            
            # Create playlist name with timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')
            playlist_name = f"{emotion.capitalize()} Mood - {timestamp}"
            
            # Create playlist
            playlist = self.sp.user_playlist_create(
                #user=user_id,
                user = "me",
                name=playlist_name,
                public=False,  # Start as private to avoid issues
                description=f"Songs for {emotion} mood from Emotion-Based Music Player"
            )
            
            # Add tracks if provided
            if track_uris and playlist:
                # Remove any None values and ensure unique
                valid_tracks = [uri for uri in track_uris if uri]
                if valid_tracks:
                    # Add in batches of 100 (Spotify limit)
                    for i in range(0, len(valid_tracks), 100):
                        batch = valid_tracks[i:i+100]
                        self.sp.playlist_add_items(playlist['id'], batch)
            
            print(f"✅ Created playlist: {playlist_name}")
            return playlist
            
        except Exception as e:
            print(f"Error creating playlist: {e}")
            return None
    
    def play_playlist(self, playlist_id):
        """
        Play a Spotify playlist
        
        NOTE: Requires Spotify Premium
        """
        if not self.is_authenticated():
            print("Not authenticated with Spotify")
            return False
        
        try:
            # Get available devices
            devices = self.sp.devices()
            
            if not devices['devices']:
                print("❌ No active Spotify device found")
                print("Please open Spotify on any device and start playing something")
                return False
            
            # Use first available device
            device_id = devices['devices'][0]['id']
            device_name = devices['devices'][0]['name']
            print(f"Using device: {device_name}")
            
            # Start playback
            self.sp.start_playback(
                device_id=device_id,
                context_uri=f"spotify:playlist:{playlist_id}"
            )
            
            # Get playlist info
            playlist = self.sp.playlist(playlist_id)
            print(f"▶️ Now playing: {playlist['name']}")
            
            return True
            
        except spotipy.SpotifyException as e:
            if e.http_status == 403:
                print("❌ Playback requires Spotify Premium")
                print("   Your account: Free tier")
                print("   Upgrade to Premium for playback control")
            else:
                print(f"Playback error: {e}")
            return False
        except Exception as e:
            print(f"Playback error: {e}")
            return False
    
    def get_emotion_playlist_id(self, emotion):
        """Get predefined playlist ID for an emotion from config"""
        return self.playlists.get(emotion.lower())
    
    # ... (keep all other methods like pause_playback, resume_playback, etc. the same)
    
    def search_track(self, query, limit=5):
        """Search for tracks"""
        if not self.is_authenticated():
            return []
        
        try:
            results = self.sp.search(q=query, type='track', limit=limit)
            return results['tracks']['items']
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def interactive_authenticate(self):
        """Interactive authentication that opens browser and handles callback"""
        if self.is_authenticated():
            print("Already authenticated!")
            return True
        
        auth_url = self.get_authorization_url()
        if not auth_url:
            print("❌ Could not get authorization URL")
            return False
        
        print(f"\n🔗 Opening browser for Spotify authorization...")
        print(f"Redirect URI: {self.redirect_uri}")
        webbrowser.open(auth_url)
        
        print("\n📝 Instructions:")
        print("1. Log in to Spotify in your browser")
        print("2. Click 'Agree' to authorize the app")
        print(f"3. You'll be redirected to: {self.redirect_uri}")
        print("4. COPY THE ENTIRE URL from your browser's address bar")
        print("5. Paste it below:\n")
        
        callback_url = input("Paste the callback URL: ").strip()
        
        # Extract code from callback URL
        if 'code=' in callback_url:
            parsed = urlparse(callback_url)
            params = parse_qs(parsed.query)
            code = params.get('code', [None])[0]
            
            if code:
                return self.handle_callback(code)
        
        print("❌ No authorization code found in URL")
        print(f"Make sure you copy the ENTIRE URL after being redirected")
        return False

# import os
# import spotipy
# from spotipy.oauth2 import SpotifyOAuth
# from dotenv import load_dotenv
# import yaml
# import webbrowser
# from urllib.parse import urlparse, parse_qs
# from datetime import datetime

# load_dotenv()

# class SpotifyClient:
#     """Spotify API client for music playback"""
    
#     def __init__(self, config_path='config/spotify_config.yaml'):
#         """Initialize Spotify client"""
#         # Load config
#         try:
#             with open(config_path, 'r') as f:
#                 full_config = yaml.safe_load(f)
#                 if not full_config or 'spotify' not in full_config:
#                     raise ValueError("Missing 'spotify' section in config file")
#                 self.config = full_config['spotify']
#                 self.playlists = full_config.get('playlists', {})
#         except FileNotFoundError:
#             print(f"❌ Config file not found: {config_path}")
#             self.config = {}
#             self.playlists = {}
#         except yaml.YAMLError as e:
#             print(f"❌ Error parsing config file: {e}")
#             self.config = {}
#             self.playlists = {}
        
#         # Get credentials (config takes priority)
#         self.client_id = self.config.get('client_id', os.getenv('SPOTIFY_CLIENT_ID', ''))
#         self.client_secret = self.config.get('client_secret', os.getenv('SPOTIFY_CLIENT_SECRET', ''))
#         self.redirect_uri = self.config.get('redirect_uri', os.getenv('SPOTIFY_REDIRECT_URI', 'http://localhost:8888/callback'))
#         self.scope = self.config.get('scope', 'user-read-playback-state user-modify-playback-state playlist-read-private playlist-modify-public')
        
#         # Check if credentials are configured
#         if not self.client_id or self.client_id in ['your_client_id_here', 'key', '']:
#             print("⚠️  Spotify credentials not configured!")
#             print("Please set your Spotify credentials in config/spotify_config.yaml")
#             print("Get them from: https://developer.spotify.com/dashboard")
        
#         self.sp = None
#         self.auth_manager = None
#         self.token_info = None
        
#         # Try to authenticate automatically
#         self.authenticate()
        
#         # Verify account status after authentication
#         if self.is_authenticated():
#             self.verify_owner_status()
    
#     def authenticate(self):
#         """Authenticate with Spotify using stored credentials"""
#         if not self.client_id or self.client_id in ['your_client_id_here', 'key', '']:
#             return False
        
#         try:
#             self.auth_manager = SpotifyOAuth(
#                 client_id=self.client_id,
#                 client_secret=self.client_secret,
#                 redirect_uri=self.redirect_uri,
#                 scope=self.scope,
#                 cache_path='.spotify_cache',
#                 show_dialog=False
#             )
            
#             # Try to get cached token
#             self.token_info = self.auth_manager.get_cached_token()
            
#             if self.token_info:
#                 self.sp = spotipy.Spotify(auth_manager=self.auth_manager)
#                 print("✅ Spotify authentication successful (cached)")
#                 return True
#             else:
#                 print("⚠️  No cached token found. Use get_authorization_url() to authenticate")
#                 return False
                
#         except Exception as e:
#             print(f"❌ Spotify authentication error: {e}")
#             return False
    
#     def get_authorization_url(self):
#         """Get Spotify authorization URL"""
#         if not self.client_id or self.client_id in ['your_client_id_here', 'key', '']:
#             print("❌ Spotify client ID not configured")
#             return None
        
#         try:
#             self.auth_manager = SpotifyOAuth(
#                 client_id=self.client_id,
#                 client_secret=self.client_secret,
#                 redirect_uri=self.redirect_uri,
#                 scope=self.scope,
#                 show_dialog=True,
#                 cache_path='.spotify_cache'
#             )
            
#             return self.auth_manager.get_authorize_url()
            
#         except Exception as e:
#             print(f"❌ Error getting authorization URL: {e}")
#             return None
    
#     def handle_callback(self, code):
#         """Handle OAuth callback"""
#         try:
#             if not self.auth_manager:
#                 self.auth_manager = SpotifyOAuth(
#                     client_id=self.client_id,
#                     client_secret=self.client_secret,
#                     redirect_uri=self.redirect_uri,
#                     scope=self.scope,
#                     cache_path='.spotify_cache'
#                 )
            
#             self.token_info = self.auth_manager.get_access_token(code)
#             self.sp = spotipy.Spotify(auth_manager=self.auth_manager)
#             print("✅ Successfully connected to Spotify!")
#             return True
#         except Exception as e:
#             print(f"❌ Spotify auth error: {e}")
#             return False
    
#     def is_authenticated(self):
#         """Check if authenticated"""
#         return self.sp is not None
    
#     def get_user_info(self):
#         """Get current user information"""
#         if not self.is_authenticated():
#             print("Not authenticated with Spotify")
#             return None
        
#         try:
#             return self.sp.current_user()
#         except Exception as e:
#             print(f"Error getting user info: {e}")
#             return None
    
#     def get_user_playlists(self, limit=20):
#         """Get user's playlists"""
#         if not self.is_authenticated():
#             return []
        
#         try:
#             results = self.sp.current_user_playlists(limit=limit)
#             return results['items']
#         except Exception as e:
#             print(f"Error getting playlists: {e}")
#             return []
    
#     def search_songs_by_emotion(self, emotion, limit=20):
#         """
#         Search for songs based on emotion
        
#         FIXED: Proper limit handling (1-50 range)
#         """
#         if not self.is_authenticated():
#             return []
        
#         # Map emotions to search queries
#         emotion_queries = {
#             'happy': ['happy', 'upbeat', 'joy', 'celebration'],
#             'sad': ['sad', 'melancholy', 'cry', 'heartbreak'],
#             'angry': ['angry', 'rage', 'metal', 'rock'],
#             'neutral': ['chill', 'ambient', 'relax', 'calm'],
#             'surprised': ['surprise', 'exciting', 'epic'],
#             'fear': ['dark', 'scary', 'suspense']
#         }
        
#         queries = emotion_queries.get(emotion.lower(), ['pop'])
#         track_uris = []
        
#         try:
#             # FIX: Ensure limit is at least 1 and not more than 50
#             per_query_limit = max(1, min(50, limit // len(queries)))
            
#             for query in queries[:3]:  # Try first 3 queries
#                 results = self.sp.search(q=query, type='track', limit=per_query_limit)
#                 for track in results['tracks']['items']:
#                     if track['uri'] not in track_uris:
#                         track_uris.append(track['uri'])
            
#             return track_uris[:limit]
            
#         except Exception as e:
#             print(f"Error searching songs: {e}")
#             return []
    
#     def search_playlists_by_emotion(self, emotion, limit=5):
#         """
#         Search for public playlists matching an emotion
        
#         Args:
#             emotion: Emotion to search for (happy, sad, angry, etc.)
#             limit: Number of playlists to return
            
#         Returns:
#             list: Playlist objects with id, name, etc.
#         """
#         if not self.is_authenticated():
#             return []
        
#         try:
#             # Search for playlists with emotion keyword
#             results = self.sp.search(q=emotion, type='playlist', limit=limit)
#             playlists = []
            
#             for playlist in results['playlists']['items']:
#                 # Filter out Spotify-owned playlists if they cause issues
#                 # You can remove this filter if Spotify playlists work for you
#                 if playlist['owner']['id'] != 'spotify':
#                     playlists.append({
#                         'id': playlist['id'],
#                         'name': playlist['name'],
#                         'description': playlist.get('description', ''),
#                         'tracks_count': playlist['tracks']['total'],
#                         'owner': playlist['owner']['display_name'],
#                         'url': playlist['external_urls']['spotify'],
#                         'uri': playlist['uri']
#                     })
            
#             return playlists
#         except Exception as e:
#             print(f"Error searching playlists: {e}")
#             return []
    
#     def get_recommendations_by_emotion(self, emotion, limit=20):
#         """
#         Get recommendations based on emotion
        
#         FIXED: Better error handling and fallback
#         """
#         if not self.is_authenticated():
#             return []
        
#         # Map emotions to seed genres and audio features
#         emotion_params = {
#             'happy': {
#                 'seed_genres': 'pop,dance',
#                 'target_valence': 0.8,
#                 'target_energy': 0.7
#             },
#             'sad': {
#                 'seed_genres': 'acoustic,blues',
#                 'target_valence': 0.2,
#                 'target_energy': 0.3
#             },
#             'angry': {
#                 'seed_genres': 'rock,metal',
#                 'target_valence': 0.3,
#                 'target_energy': 0.9
#             },
#             'neutral': {
#                 'seed_genres': 'chill,ambient',
#                 'target_valence': 0.5,
#                 'target_energy': 0.4
#             }
#         }
        
#         params = emotion_params.get(emotion.lower(), emotion_params['neutral'])
        
#         try:
#             # FIX: Ensure limit is valid (1-100)
#             valid_limit = max(1, min(100, limit))
            
#             results = self.sp.recommendations(
#                 seed_genres=params['seed_genres'].split(','),
#                 limit=valid_limit,
#                 target_valence=params['target_valence'],
#                 target_energy=params['target_energy']
#             )
            
#             return [track['uri'] for track in results['tracks']]
            
#         except Exception as e:
#             print(f"Error getting recommendations: {e}")
#             # Fallback to search
#             print("Falling back to search...")
#             return self.search_songs_by_emotion(emotion, limit)
    
#     def create_emotion_playlist(self, emotion, track_uris=None):
#         """
#         Create a playlist for detected emotion
        
#         FIXED: Updated to use 'me' endpoint (2026 API requirement)
#         """
#         if not self.is_authenticated():
#             print("Not authenticated with Spotify")
#             return None
        
#         try:
#             # Create playlist name with timestamp
#             timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')
#             playlist_name = f"{emotion.capitalize()} Mood - {timestamp}"
            
#             # --- CRITICAL FIX: Use 'me' instead of user_id ---
#             playlist = self.sp.user_playlist_create(
#                 user='me',  # 'me' is the special keyword for current user
#                 name=playlist_name,
#                 public=False,
#                 description=f"Songs for {emotion} mood from Emotion-Based Music Player"
#             )
#             # --- END OF FIX ---
            
#             # Add tracks if provided
#             if track_uris and playlist:
#                 # Remove any None values and ensure unique
#                 valid_tracks = [uri for uri in track_uris if uri]
#                 if valid_tracks:
#                     # Add in batches of 100 (Spotify limit)
#                     for i in range(0, len(valid_tracks), 100):
#                         batch = valid_tracks[i:i+100]
#                         self.sp.playlist_add_items(playlist['id'], batch)
            
#             print(f"✅ Created playlist: {playlist_name}")
#             return playlist
            
#         except Exception as e:
#             print(f"Error creating playlist: {e}")
#             return None
    
#     def play_playlist(self, playlist_id):
#         """
#         Play a Spotify playlist
        
#         NOTE: Requires Spotify Premium
#         """
#         if not self.is_authenticated():
#             print("Not authenticated with Spotify")
#             return False
        
#         try:
#             # Get available devices
#             devices = self.sp.devices()
            
#             if not devices['devices']:
#                 print("❌ No active Spotify device found")
#                 print("Please open Spotify on any device and start playing something")
#                 return False
            
#             # Use first available device
#             device_id = devices['devices'][0]['id']
#             device_name = devices['devices'][0]['name']
#             print(f"Using device: {device_name}")
            
#             # Start playback
#             self.sp.start_playback(
#                 device_id=device_id,
#                 context_uri=f"spotify:playlist:{playlist_id}"
#             )
            
#             # Get playlist info
#             playlist = self.sp.playlist(playlist_id)
#             print(f"▶️ Now playing: {playlist['name']}")
            
#             return True
            
#         except spotipy.SpotifyException as e:
#             if e.http_status == 403:
#                 print("❌ Playback requires Spotify Premium")
#                 print("   Your account: Free tier")
#                 print("   Upgrade to Premium for playback control")
#             else:
#                 print(f"Playback error: {e}")
#             return False
#         except Exception as e:
#             print(f"Playback error: {e}")
#             return False
    
#     def get_emotion_playlist_id(self, emotion):
#         """Get predefined playlist ID for an emotion from config"""
#         return self.playlists.get(emotion.lower())
    
#     def pause_playback(self):
#         """Pause current playback"""
#         if self.is_authenticated():
#             try:
#                 self.sp.pause_playback()
#                 return True
#             except:
#                 return False
#         return False
    
#     def resume_playback(self):
#         """Resume playback"""
#         if self.is_authenticated():
#             try:
#                 self.sp.start_playback()
#                 return True
#             except:
#                 return False
#         return False
    
#     def skip_to_next(self):
#         """Skip to next track"""
#         if self.is_authenticated():
#             try:
#                 self.sp.next_track()
#                 return True
#             except:
#                 return False
#         return False
    
#     def skip_to_previous(self):
#         """Skip to previous track"""
#         if self.is_authenticated():
#             try:
#                 self.sp.previous_track()
#                 return True
#             except:
#                 return False
#         return False
    
#     def get_current_playback(self):
#         """Get current playback state"""
#         if self.is_authenticated():
#             try:
#                 return self.sp.current_playback()
#             except:
#                 return None
#         return None
    
#     def get_current_track(self):
#         """Get currently playing track info"""
#         playback = self.get_current_playback()
#         if playback and playback.get('item'):
#             track = playback['item']
#             return {
#                 'name': track['name'],
#                 'artist': track['artists'][0]['name'],
#                 'album': track['album']['name'],
#                 'image': track['album']['images'][0]['url'] if track['album'].get('images') else None,
#                 'duration_ms': track['duration_ms'],
#                 'progress_ms': playback['progress_ms'],
#                 'is_playing': playback['is_playing']
#             }
#         return None
    
#     def set_volume(self, volume_percent):
#         """Set playback volume"""
#         if self.is_authenticated():
#             try:
#                 self.sp.volume(volume_percent)
#                 return True
#             except:
#                 return False
#         return False
    
#     def search_track(self, query, limit=5):
#         """Search for tracks"""
#         if not self.is_authenticated():
#             return []
        
#         try:
#             results = self.sp.search(q=query, type='track', limit=limit)
#             return results['tracks']['items']
#         except Exception as e:
#             print(f"Search error: {e}")
#             return []
    
#     def add_to_queue(self, track_uri):
#         """Add track to queue"""
#         if self.is_authenticated():
#             try:
#                 self.sp.add_to_queue(track_uri)
#                 return True
#             except:
#                 return False
#         return False
    
#     def interactive_authenticate(self):
#         """Interactive authentication that opens browser and handles callback"""
#         if self.is_authenticated():
#             print("Already authenticated!")
#             return True
        
#         auth_url = self.get_authorization_url()
#         if not auth_url:
#             print("❌ Could not get authorization URL")
#             return False
        
#         print(f"\n🔗 Opening browser for Spotify authorization...")
#         print(f"Redirect URI: {self.redirect_uri}")
#         webbrowser.open(auth_url)
        
#         print("\n📝 Instructions:")
#         print("1. Log in to Spotify in your browser")
#         print("2. Click 'Agree' to authorize the app")
#         print(f"3. You'll be redirected to: {self.redirect_uri}")
#         print("4. COPY THE ENTIRE URL from your browser's address bar")
#         print("5. Paste it below:\n")
        
#         callback_url = input("Paste the callback URL: ").strip()
        
#         # Extract code from callback URL
#         if 'code=' in callback_url:
#             parsed = urlparse(callback_url)
#             params = parse_qs(parsed.query)
#             code = params.get('code', [None])[0]
            
#             if code:
#                 return self.handle_callback(code)
        
#         print("❌ No authorization code found in URL")
#         print(f"Make sure you copy the ENTIRE URL after being redirected")
#         return False
    
#     def verify_owner_status(self):
#         """
#         Verify that authenticated user is the app owner and has Premium
#         Call this after authentication to debug account issues
#         """
#         if not self.is_authenticated():
#             print("❌ Not authenticated - cannot verify owner status")
#             return False
        
#         try:
#             user = self.sp.current_user()
#             current_user_id = user['id']
#             current_user_email = user.get('email', 'No email provided')
#             current_product = user.get('product', 'unknown')
            
#             print("\n" + "="*60)
#             print("🔍 SPOTIFY ACCOUNT VERIFICATION")
#             print("="*60)
#             print(f"✅ Authenticated successfully!")
#             print(f"📧 Email: {current_user_email}")
#             print(f"🆔 User ID: {current_user_id}")
#             print(f"💿 Account type: {current_product}")
            
#             # Check if Premium
#             if current_product == 'premium':
#                 print("✅ PREMIUM ACCOUNT CONFIRMED!")
#                 print("   Your account has playback privileges.")
#                 is_premium = True
#             else:
#                 print("❌ NOT A PREMIUM ACCOUNT")
#                 print("   Playback control requires Premium.")
#                 print("   Upgrade at: https://www.spotify.com/premium/")
#                 is_premium = False
            
#             # Get app owner info hint
#             print("\n📋 VERIFICATION STEPS:")
#             print("   1. Go to https://developer.spotify.com/dashboard")
#             print("   2. Click on your app (check Client ID matches yours)")
#             print("   3. Look at the 'Owner' email at the top of the page")
#             print(f"   4. Compare with authenticated email: {current_user_email}")
#             print("\n   🔑 Your Client ID: " + self.client_id[:10] + "...")
            
#             if is_premium:
#                 print("\n✅ Account verification complete!")
#                 print("   If playback still fails, the issue is likely:")
#                 print("   • You're not using the app owner account")
#                 print("   • Token propagation delay (wait 24h)")
#             else:
#                 print("\n❌ Account verification FAILED!")
#                 print("   You must have a Premium account for playback.")
            
#             print("="*60 + "\n")
            
#             return is_premium
            
#         except Exception as e:
#             print(f"❌ Error checking account: {e}")
#             return False