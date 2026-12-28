c Options for fixed form: no end at column 72, texts filled up to column 100 and D lines as statements
      program long_lines
      implicit none
      integer long_name_of_a_variable, other_long_name_of_a_variable, third_long_name_of_a_var, i
      character(len=60) text
!GCC$ attributes cdecl :: long_lines
      long_name_of_a_variable = 1
      other_long_name_of_a_variable = long_name_of_a_variable + 1 + long_name_of_a_variable * 10
d     other_long_name_of_a_variable = other_long_name_of_a_variable
d    1  + 100
      text = 'a text that goes on after column 72 and further
     1 on'
      print *, other_long_name_of_a_variable, '[', text, ']'
      end
