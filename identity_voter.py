from collections import deque, Counter

class IdentityVoter:
    """
    Layer 3: Temporal Identity Smoothing
    Applies majority voting over a rolling window to prevent spurious identity flips.
    """
    def __init__(self, window_size, supermajority_ratio):
        self.window_size = window_size
        self.supermajority_ratio = supermajority_ratio
        # dict: persistent_id (resolved track target)
        self.active_identity = {}  
        # dict: deque of recent AI votes
        self.history = {}

    def add_vote(self, track_id, persistent_id):
        """
        Add an AI recognition vote for a track and evaluate if the identity should change.
        Returns the resolved identity for this track_id.
        """
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.window_size)
        
        self.history[track_id].append(persistent_id)
        
        return self.resolve_identity(track_id)

    def resolve_identity(self, track_id):
        """
        Determine the current official identity based on the voting history.
        Enforces 3-vote minimum cold-start and 60% supermajority.
        """
        if track_id not in self.history:
            return "unknown"
            
        votes = self.history[track_id]
        total_votes = len(votes)
        
        # Cold start prevention: minimum 3 votes needed.
        if total_votes < 3:
            return "unknown"
            
        counts = Counter(votes)
        top_candidate, top_count = counts.most_common(1)[0]
        
        ratio = top_count / total_votes
        
        if ratio > self.supermajority_ratio:
            self.active_identity[track_id] = top_candidate
            return top_candidate
        
        # If no supermajority, fall back to whatever the active identity was
        # (If it never had an active identity, it stays unknown)
        return self.active_identity.get(track_id, "unknown")
    
    def remove_track(self, track_id):
        """Clean up when a track is dead for good."""
        if track_id in self.history:
            del self.history[track_id]
        if track_id in self.active_identity:
            del self.active_identity[track_id]
            
    def resurrect_track(self, old_track_id, new_track_id):
        """When Layer 5 resurrects a track, seamlessly move its voting history over."""
        if old_track_id in self.history:
            self.history[new_track_id] = self.history.pop(old_track_id)
        if old_track_id in self.active_identity:
            self.active_identity[new_track_id] = self.active_identity.pop(old_track_id)
