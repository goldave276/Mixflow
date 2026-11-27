import { describe, expect, it } from 'vitest';
import { parseFileDisplayMeta } from '../fileMeta';

describe('parseFileDisplayMeta', () => {
  it('extrait artiste et titre sur un nom de fichier standard', () => {
    expect(parseFileDisplayMeta('01 - DJ Tarico - Yaba Buluku.mp3')).toEqual({
      artist: 'DJ Tarico',
      title: 'Yaba Buluku',
    });
  });

  it('retourne Fichier local si aucun séparateur artiste n’est présent', () => {
    expect(parseFileDisplayMeta('Elumelu.m4a')).toEqual({
      artist: 'Fichier local',
      title: 'Elumelu',
    });
  });
});
