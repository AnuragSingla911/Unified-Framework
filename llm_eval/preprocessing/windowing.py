"""Windowing utilities for long dialogues."""

from typing import Optional

from llm_eval.schema import Dialogue, Turn


class DialogueWindower:
    """Create windows from long dialogues for more focused evaluation."""
    
    @staticmethod
    def sliding_window(
        dialogue: Dialogue,
        window_size: int,
        stride: int,
        min_window_size: Optional[int] = None
    ) -> list[Dialogue]:
        """Create sliding windows from a dialogue.
        
        Args:
            dialogue: Source dialogue
            window_size: Number of turns per window
            stride: Step size between windows
            min_window_size: Minimum window size (defaults to window_size)
            
        Returns:
            List of windowed dialogues
        """
        if min_window_size is None:
            min_window_size = window_size
        
        turns = dialogue.turns
        if len(turns) <= window_size:
            return [dialogue]
        
        windows = []
        for start_idx in range(0, len(turns), stride):
            end_idx = min(start_idx + window_size, len(turns))
            
            # Skip if window is too small
            if end_idx - start_idx < min_window_size:
                break
            
            window_turns = []
            for new_idx, turn in enumerate(turns[start_idx:end_idx]):
                window_turns.append(Turn(
                    conv_id=f"{dialogue.conv_id}_w{start_idx}",
                    turn_index=new_idx,
                    speaker=turn.speaker,
                    text=turn.text,
                    meta={**turn.meta, "window_start": start_idx, "original_index": turn.turn_index}
                ))
            
            windows.append(Dialogue(
                conv_id=f"{dialogue.conv_id}_w{start_idx}",
                turns=window_turns,
                category=dialogue.category,
                references={
                    **(dialogue.references or {}),
                    "window_start": start_idx,
                    "window_end": end_idx,
                    "original_conv_id": dialogue.conv_id
                }
            ))
        
        return windows
    
    @staticmethod
    def exchange_windows(
        dialogue: Dialogue,
        exchanges_per_window: int,
        overlap: int = 0
    ) -> list[Dialogue]:
        """Create windows based on user-model exchanges.
        
        Args:
            dialogue: Source dialogue
            exchanges_per_window: Number of exchanges per window
            overlap: Number of overlapping exchanges between windows
            
        Returns:
            List of windowed dialogues
        """
        exchanges = dialogue.get_exchanges()
        if len(exchanges) <= exchanges_per_window:
            return [dialogue]
        
        windows = []
        stride = exchanges_per_window - overlap
        
        for start_idx in range(0, len(exchanges), stride):
            end_idx = min(start_idx + exchanges_per_window, len(exchanges))
            
            window_turns = []
            turn_idx = 0
            for user_turn, model_turn in exchanges[start_idx:end_idx]:
                window_turns.append(Turn(
                    conv_id=f"{dialogue.conv_id}_ex{start_idx}",
                    turn_index=turn_idx,
                    speaker="user",
                    text=user_turn.text,
                    meta={**user_turn.meta, "exchange_index": start_idx + turn_idx // 2}
                ))
                turn_idx += 1
                
                window_turns.append(Turn(
                    conv_id=f"{dialogue.conv_id}_ex{start_idx}",
                    turn_index=turn_idx,
                    speaker="model",
                    text=model_turn.text,
                    meta={**model_turn.meta, "exchange_index": start_idx + turn_idx // 2}
                ))
                turn_idx += 1
            
            windows.append(Dialogue(
                conv_id=f"{dialogue.conv_id}_ex{start_idx}",
                turns=window_turns,
                category=dialogue.category,
                references={
                    **(dialogue.references or {}),
                    "exchange_start": start_idx,
                    "exchange_end": end_idx,
                    "original_conv_id": dialogue.conv_id
                }
            ))
            
            # Break if we've reached the end
            if end_idx >= len(exchanges):
                break
        
        return windows
    
    @staticmethod
    def context_aware_split(
        dialogue: Dialogue,
        max_turns: int,
        preserve_context_turns: int = 2
    ) -> list[Dialogue]:
        """Split dialogue while preserving recent context.
        
        Args:
            dialogue: Source dialogue
            max_turns: Maximum turns per split
            preserve_context_turns: Number of context turns to preserve
            
        Returns:
            List of split dialogues with context
        """
        turns = dialogue.turns
        if len(turns) <= max_turns:
            return [dialogue]
        
        splits = []
        start_idx = 0
        
        while start_idx < len(turns):
            # Include context from previous split
            context_start = max(0, start_idx - preserve_context_turns)
            end_idx = min(start_idx + max_turns, len(turns))
            
            split_turns = []
            for new_idx, turn in enumerate(turns[context_start:end_idx]):
                is_context = (context_start + new_idx) < start_idx
                split_turns.append(Turn(
                    conv_id=f"{dialogue.conv_id}_s{start_idx}",
                    turn_index=new_idx,
                    speaker=turn.speaker,
                    text=turn.text,
                    meta={
                        **turn.meta,
                        "is_context": is_context,
                        "original_index": turn.turn_index
                    }
                ))
            
            splits.append(Dialogue(
                conv_id=f"{dialogue.conv_id}_s{start_idx}",
                turns=split_turns,
                category=dialogue.category,
                references={
                    **(dialogue.references or {}),
                    "split_start": start_idx,
                    "context_turns": preserve_context_turns,
                    "original_conv_id": dialogue.conv_id
                }
            ))
            
            start_idx = end_idx
        
        return splits

