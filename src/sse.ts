export interface SseEvent {
  type: string;
  [key: string]: unknown;
}

/** Encode one server-sent event with a complete data frame and terminating blank line. */
export function encodeSseEvent(event: SseEvent): string {
  return `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
}
