import { createContext, useContext } from "react";

/** Opens the player panel for a player id; null outside the app shell (no panel to open). */
export const PlayerContext = createContext<((id: string) => void) | null>(null);
export const useOpenPlayer = () => useContext(PlayerContext);
