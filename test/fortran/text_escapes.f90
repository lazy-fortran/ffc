!$fo language(gnu) escapes(backslash)
print '(2a)', 'tab\tbell', '\x41\\\u0042'
print *, len('\n'), ichar('\0'), ichar(4_'\u20ac'), len(4_'\U0001f600\q'), 'it''s'
end
