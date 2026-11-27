import { describe, expect, it } from 'vitest';
import {
  computeMuteToggle,
  resolveKeyboardShortcut,
} from '../keyboardShortcuts';

describe('keyboardShortcuts — resolveKeyboardShortcut', () => {
  it('résout les actions lecture, stop, mute, navigation et volume', () => {
    expect(resolveKeyboardShortcut({ key: ' ', code: 'Space' })).toEqual({
      type: 'togglePlay',
    });
    expect(resolveKeyboardShortcut({ key: 's' })).toEqual({ type: 'stop' });
    expect(resolveKeyboardShortcut({ key: 'M' })).toEqual({ type: 'toggleMute' });
    expect(resolveKeyboardShortcut({ key: 'ArrowLeft' })).toEqual({
      type: 'seekDelta',
      deltaSec: -5,
    });
    expect(resolveKeyboardShortcut({ key: 'ArrowRight' })).toEqual({
      type: 'seekDelta',
      deltaSec: 5,
    });
    expect(resolveKeyboardShortcut({ key: 'ArrowLeft', shiftKey: true })).toEqual({
      type: 'prev',
    });
    expect(resolveKeyboardShortcut({ key: 'ArrowRight', shiftKey: true })).toEqual({
      type: 'next',
    });
    expect(resolveKeyboardShortcut({ key: 'ArrowUp' })).toEqual({
      type: 'volumeDelta',
      delta: 0.05,
    });
    expect(resolveKeyboardShortcut({ key: 'ArrowDown' })).toEqual({
      type: 'volumeDelta',
      delta: -0.05,
    });
  });

  it('ignore les champs de saisie, modificateurs système et Espace sur un bouton', () => {
    expect(resolveKeyboardShortcut({ key: ' ', targetTagName: 'INPUT' })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 'm', targetTagName: 'TEXTAREA' })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 's', targetTagName: 'SELECT' })).toBeNull();
    expect(resolveKeyboardShortcut({ key: ' ', targetIsEditable: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: ' ', targetTagName: 'BUTTON' })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 'm', ctrlKey: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 's', metaKey: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 'ArrowLeft', altKey: true })).toBeNull();
  });

  it('évite la répétition auto sur togglePlay/stop/mute/prev/next mais l’autorise sur seek/volume', () => {
    expect(resolveKeyboardShortcut({ key: ' ', repeat: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 'm', repeat: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 's', repeat: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 'ArrowRight', shiftKey: true, repeat: true })).toBeNull();
    expect(resolveKeyboardShortcut({ key: 'ArrowRight', repeat: true })).toEqual({
      type: 'seekDelta',
      deltaSec: 5,
    });
    expect(resolveKeyboardShortcut({ key: 'ArrowUp', repeat: true })).toEqual({
      type: 'volumeDelta',
      delta: 0.05,
    });
  });
});

describe('keyboardShortcuts — computeMuteToggle', () => {
  it('coupe le son en mémorisant le niveau, puis le restaure au second appel', () => {
    const muted = computeMuteToggle(0.6, 0.85);
    expect(muted).toEqual({ nextVolume: 0, nextLastNonZero: 0.6 });

    const unmuted = computeMuteToggle(muted.nextVolume, muted.nextLastNonZero);
    expect(unmuted).toEqual({ nextVolume: 0.6, nextLastNonZero: 0.6 });
  });

  it('restaure 0.85 par défaut si le volume initial était déjà à 0', () => {
    expect(computeMuteToggle(0, 0)).toEqual({
      nextVolume: 0.85,
      nextLastNonZero: 0.85,
    });
  });
});
