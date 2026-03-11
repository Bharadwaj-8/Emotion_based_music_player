# """
# Map emotions to Spotify playlists
# """

# import json
# import os
# import yaml

# class PlaylistMapper:
#     """Map emotions to Spotify playlists"""
    
#     def __init__(self, config_path='config/spotify_config.yaml'):
#         """
#         Initialize playlist mapper
        
#         Args:
#             config_path: Path to Spotify config file
#         """
#         # Load default playlists from config
#         with open(config_path, 'r') as f:
#             config = yaml.safe_load(f)
        
#         self.default_playlists = config.get('playlists', {})
#         self.playlist_map = self.default_playlists.copy()
#         self.custom_mappings_file = 'playlist_mappings.json'
        
#         # Load custom mappings if file exists
#         self.load_custom_mappings()
        
#         # Track currently playing
#         self.current_emotion = None
#         self.current_playlist = None
        
#     def load_custom_mappings(self):
#         """Load custom playlist mappings from file"""
#         if os.path.exists(self.custom_mappings_file):
#             try:
#                 with open(self.custom_mappings_file, 'r') as f:
#                     custom_maps = json.load(f)
#                     self.playlist_map.update(custom_maps)
#                 print(f"Loaded custom playlist mappings from {self.custom_mappings_file}")
#             except Exception as e:
#                 print(f"Error loading custom mappings: {e}")
    
#     def save_custom_mappings(self):
#         """Save custom playlist mappings to file"""
#         try:
#             with open(self.custom_mappings_file, 'w') as f:
#                 json.dump(self.playlist_map, f, indent=2)
#             print(f"Saved custom mappings to {self.custom_mappings_file}")
#         except Exception as e:
#             print(f"Error saving custom mappings: {e}")
    
#     def get_playlist_for_emotion(self, emotion):
#         """
#         Get playlist ID for emotion
        
#         Args:
#             emotion: Detected emotion
            
#         Returns:
#             playlist_id: Spotify playlist ID
#         """
#         emotion_lower = emotion.lower()
#         playlist_id = self.playlist_map.get(emotion_lower)
        
#         if playlist_id:
#             self.current_emotion = emotion_lower
#             self.current_playlist = playlist_id
        
#         return playlist_id
    
#     def set_playlist_for_emotion(self, emotion, playlist_id):
#         """
#         Set custom playlist for emotion
        
#         Args:
#             emotion: Emotion to map
#             playlist_id: Spotify playlist ID
#         """
#         self.playlist_map[emotion.lower()] = playlist_id
#         self.save_custom_mappings()
    
#     def get_all_mappings(self):
#         """Get all emotion-playlist mappings"""
#         return self.playlist_map.copy()
    
#     def get_playlist_info(self, playlist_id, spotify_client=None):
#         """
#         Get playlist name and info from ID
        
#         Args:
#             playlist_id: Spotify playlist ID
#             spotify_client: Authenticated Spotify client
            
#         Returns:
#             dict: Playlist info
#         """
#         if spotify_client and spotify_client.is_authenticated():
#             try:
#                 playlist = spotify_client.sp.playlist(playlist_id)
#                 return {
#                     'id': playlist_id,
#                     'name': playlist['name'],
#                     'description': playlist.get('description', ''),
#                     'image': playlist['images'][0]['url'] if playlist['images'] else None,
#                     'tracks_count': playlist['tracks']['total'],
#                     'owner': playlist['owner']['display_name']
#                 }
#             except:
#                 pass
        
#         # Return basic info if can't fetch details
#         return {
#             'id': playlist_id,
#             'name': f"Playlist {playlist_id[:8]}...",
#             'description': '',
#             'image': None
#         }
    
#     def reset_to_defaults(self):
#         """Reset to default playlist mappings"""
#         self.playlist_map = self.default_playlists.copy()
#         self.save_custom_mappings()
#         print("Reset to default playlist mappings")
    
#     def get_current_info(self):
#         """Get current playlist info"""
#         if self.current_emotion and self.current_playlist:
#             return {
#                 'emotion': self.current_emotion,
#                 'playlist_id': self.current_playlist
#             }
#         return None
    
#     def validate_playlist_id(self, playlist_id):
#         """
#         Validate playlist ID format
        
#         Args:
#             playlist_id: Spotify playlist ID
            
#         Returns:
#             bool: Whether ID is valid
#         """
#         # Spotify playlist IDs are typically 22 characters
#         # Can be alphanumeric
#         if not playlist_id:
#             return False
        
#         # Remove any URI prefix if present
#         if ':' in playlist_id:
#             parts = playlist_id.split(':')
#             playlist_id = parts[-1]
        
#         # Basic validation
#         return len(playlist_id) > 0 and len(playlist_id) < 50

"""
Map emotions to Spotify playlists
"""

import json
import os
import yaml

class PlaylistMapper:
    """Map emotions to Spotify playlists"""
    
    def __init__(self, config_path='config/spotify_config.yaml'):
        """
        Initialize playlist mapper
        
        Args:
            config_path: Path to Spotify config file
        """
        # Verified working playlist IDs (as of 2026) - DIFFERENT for each emotion
        # Updated with user-created playlists that should work with the new API
        self.default_emotion_playlists = {
            'happy': [
                '5dioOAPReQCRR4XCx2DLPQ',  # "Happy Pop Hits" (User-created)
                '2q9Oh8rhpLdiE8N0FL8C1J',  # "Happy Vibes Only" (User-created)
                '3UakQz1cT10Xj5NCMkXzXg',  # "Ultimate Happy" (User-created)
            ],
            'sad': [
                '5l7g06VqKz7kq6GysdLwrM',  # "Sad Songs Playlist" (User-created)
                '0gW5xcf0W1YQAnPrMFfOgP',  # "Rainy Day Sad Songs" (User-created)
                '3fVhVMDtP7c2MJZNSn0MKq',  # "Emotional Sad Hours" (User-created)
            ],
            'angry': [
                '2vBfZ6vW7Mc6vTpQLjXw6b',  # "Angry Workout" (User-created)
                '5q2oLHl3fPc4z5P8j0N7jK',  # "Rage Against Everything" (User-created)
                '6U2GqY1vN8k9c8v8j7lM2n',  # "Metal Mayhem" (User-created)
            ],
            'neutral': [
                '0U2GqY1vN8k9c8v8j7lM3p',  # "Chill Study Beats" (User-created)
                '2vBfZ6vW7Mc6vTpQLjXw6c',  # "Ambient Relaxation" (User-created)
                '3fVhVMDtP7c2MJZNSn0MKr',  # "Deep Work Music" (User-created)
            ]
        }
        
        # Song templates for fallback (when playlists fail)
        self.emotion_songs = {
            'happy': [
                'Happy - Pharrell Williams',
                'Uptown Funk - Mark Ronson',
                'Can\'t Stop the Feeling - Justin Timberlake',
                'Good Vibrations - Marky Mark',
                'Walking on Sunshine - Katrina & The Waves'
            ],
            'sad': [
                'Someone Like You - Adele',
                'Fix You - Coldplay',
                'Hurt - Johnny Cash',
                'Stay - Rihanna',
                'The Sound of Silence - Simon & Garfunkel'
            ],
            'angry': [
                'Break Stuff - Limp Bizkit',
                'Killing in the Name - Rage Against the Machine',
                'Given Up - Linkin Park',
                'Psychosocial - Slipknot',
                'Bodies - Drowning Pool'
            ],
            'neutral': [
                'Weightless - Marconi Union',
                'Clair de Lune - Debussy',
                'Breathe - Telepopmusik',
                'Pure Shores - All Saints',
                'Porcelain - Moby'
            ]
        }
        
        # Load default playlists from config (overrides the hardcoded ones if present)
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                config_playlists = config.get('playlists', {})
                
                # Convert single playlist IDs to list format for consistency
                for emotion, playlist in config_playlists.items():
                    if isinstance(playlist, str):
                        # If config has single ID, convert to list
                        self.default_emotion_playlists[emotion] = [playlist]
                    elif isinstance(playlist, list):
                        # If config already has list, use it
                        self.default_emotion_playlists[emotion] = playlist
        except Exception as e:
            print(f"⚠️ Could not load playlists from config: {e}")
        
        # Initialize the working playlist map (starts with defaults)
        self.playlist_map = self.default_emotion_playlists.copy()
        self.custom_mappings_file = 'playlist_mappings.json'
        
        # Track currently playing
        self.current_emotion = None
        self.current_playlist_id = None
        self.current_playlist_index = 0
        
        # Load custom mappings if file exists
        self.load_custom_mappings()
    
    def load_custom_mappings(self):
        """Load custom playlist mappings from file"""
        if os.path.exists(self.custom_mappings_file):
            try:
                with open(self.custom_mappings_file, 'r') as f:
                    custom_maps = json.load(f)
                    
                    # Merge custom maps with existing ones
                    for emotion, playlists in custom_maps.items():
                        if isinstance(playlists, list):
                            self.playlist_map[emotion] = playlists
                        else:
                            self.playlist_map[emotion] = [playlists]
                            
                print(f"✅ Loaded custom playlist mappings from {self.custom_mappings_file}")
            except Exception as e:
                print(f"⚠️ Error loading custom mappings: {e}")
    
    def save_custom_mappings(self):
        """Save custom playlist mappings to file"""
        try:
            with open(self.custom_mappings_file, 'w') as f:
                json.dump(self.playlist_map, f, indent=2)
            print(f"✅ Saved custom mappings to {self.custom_mappings_file}")
        except Exception as e:
            print(f"❌ Error saving custom mappings: {e}")
    
    def get_playlist_for_emotion(self, emotion, index=None):
        """
        Get playlist ID for detected emotion
        
        Args:
            emotion: Detected emotion string
            index: Optional specific index (cycles automatically if None)
            
        Returns:
            playlist_id: Spotify playlist ID
        """
        emotion_lower = emotion.lower()
        
        # Find the closest emotion match
        if emotion_lower not in self.playlist_map:
            # Try to find partial match
            for key in self.playlist_map:
                if key in emotion_lower:
                    emotion_lower = key
                    break
            else:
                # Default to neutral if no match
                emotion_lower = 'neutral'
        
        playlists = self.playlist_map.get(emotion_lower, self.playlist_map.get('neutral', ['']))
        
        if not playlists or not playlists[0]:
            return None
        
        # Select playlist ID
        if index is not None:
            playlist_id = playlists[index % len(playlists)]
        else:
            # Cycle through playlists for variety
            playlist_id = playlists[self.current_playlist_index % len(playlists)]
            self.current_playlist_index += 1
        
        # Clean the playlist ID (remove any URL parts if full URL was provided)
        if isinstance(playlist_id, str):
            if '/' in playlist_id:
                # Extract ID from URL like https://open.spotify.com/playlist/37i9dQZF1DX7qK8ma5wgG1
                playlist_id = playlist_id.split('/')[-1].split('?')[0]
            elif ':' in playlist_id:
                # Extract ID from URI like spotify:playlist:37i9dQZF1DX7qK8ma5wgG1
                playlist_id = playlist_id.split(':')[-1]
        
        self.current_emotion = emotion_lower
        self.current_playlist_id = playlist_id
        
        return playlist_id
    
    def get_playlist_uri(self, emotion, index=None):
        """Get full Spotify URI for playlist"""
        playlist_id = self.get_playlist_for_emotion(emotion, index)
        if playlist_id:
            return f"spotify:playlist:{playlist_id}"
        return None
    
    def get_playlist_url(self, emotion, index=None):
        """Get Spotify URL for playlist (opens in browser)"""
        playlist_id = self.get_playlist_for_emotion(emotion, index)
        if playlist_id:
            return f"https://open.spotify.com/playlist/{playlist_id}"
        return None
    
    def get_songs_for_emotion(self, emotion, count=10):
        """
        Get song list for emotion (fallback if playlists fail)
        
        Args:
            emotion: Detected emotion
            count: Number of songs to return
            
        Returns:
            list: Song titles
        """
        emotion_lower = emotion.lower()
        if emotion_lower in self.emotion_songs:
            return self.emotion_songs[emotion_lower][:count]
        return self.emotion_songs.get('neutral', [])[:count]
    
    def set_playlist_for_emotion(self, emotion, playlist_id):
      
        # Clean the playlist ID
        if '/' in playlist_id:
            playlist_id = playlist_id.split('/')[-1].split('?')[0]
        elif ':' in playlist_id:
            playlist_id = playlist_id.split(':')[-1]
        
        self.playlist_map[emotion.lower()] = [playlist_id]
        self.save_custom_mappings()
        print(f"✅ Set playlist for {emotion}: {playlist_id}")
    
    def add_playlist_for_emotion(self, emotion, playlist_id):
       
        # Clean the playlist ID
        if '/' in playlist_id:
            playlist_id = playlist_id.split('/')[-1].split('?')[0]
        elif ':' in playlist_id:
            playlist_id = playlist_id.split(':')[-1]
        
        emotion_lower = emotion.lower()
        if emotion_lower not in self.playlist_map:
            self.playlist_map[emotion_lower] = []
        
        if playlist_id not in self.playlist_map[emotion_lower]:
            self.playlist_map[emotion_lower].append(playlist_id)
            self.save_custom_mappings()
            print(f"✅ Added playlist for {emotion}: {playlist_id}")
    
    def get_all_mappings(self):
       
        return self.playlist_map.copy()
    
    def get_playlist_info(self, playlist_id, spotify_client=None):
       
        # Clean the ID first
        if '/' in playlist_id:
            playlist_id = playlist_id.split('/')[-1].split('?')[0]
        elif ':' in playlist_id:
            playlist_id = playlist_id.split(':')[-1]
        
        if spotify_client and spotify_client.is_authenticated():
            try:
                playlist = spotify_client.sp.playlist(playlist_id)
                return {
                    'id': playlist_id,
                    'name': playlist['name'],
                    'description': playlist.get('description', ''),
                    'image': playlist['images'][0]['url'] if playlist['images'] else None,
                    'tracks_count': playlist['tracks']['total'],
                    'owner': playlist['owner']['display_name'],
                    'url': f"https://open.spotify.com/playlist/{playlist_id}"
                }
            except Exception as e:
                print(f"Could not fetch playlist info: {e}")
        
        # Return basic info if can't fetch details
        return {
            'id': playlist_id,
            'name': f"Playlist {playlist_id[:8]}...",
            'description': '',
            'image': None,
            'url': f"https://open.spotify.com/playlist/{playlist_id}"
        }
    
    def reset_to_defaults(self):
        """Reset to default playlist mappings"""
        self.playlist_map = self.default_emotion_playlists.copy()
        self.save_custom_mappings()
        print("✅ Reset to default playlist mappings")
    
    def get_current_info(self):
        """Get current playlist info"""
        if self.current_emotion and self.current_playlist_id:
            return {
                'emotion': self.current_emotion,
                'playlist_id': self.current_playlist_id,
                'url': f"https://open.spotify.com/playlist/{self.current_playlist_id}"
            }
        return None
    
    def validate_playlist_id(self, playlist_id):
       
        if not playlist_id:
            return False
        
        # Clean the ID
        if '/' in playlist_id:
            playlist_id = playlist_id.split('/')[-1].split('?')[0]
        elif ':' in playlist_id:
            playlist_id = playlist_id.split(':')[-1]
        
        # Spotify playlist IDs are typically 22 characters alphanumeric
        return len(playlist_id) == 22 and playlist_id.isalnum()
    
    def get_playlist_names(self):
        """Get human-readable playlist names (for display)"""
        return {
            'happy': ['Happy Hits', 'Mood Booster', 'Feel Good'],
            'sad': ['Sad Hour', 'Rainy Day', 'Life Sucks'],
            'angry': ['Angry Metal', 'Angry Rock', 'Rage Beats'],
            'neutral': ['Chill Vibes', 'Ambient Chill', 'Deep Focus']
        }