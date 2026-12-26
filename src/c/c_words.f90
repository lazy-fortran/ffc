! Names with a meaning in C. They are entered first, so the number of each is a constant.
module c_words
  use names, only: name_table, open_names, enter_text
  implicit none
  public

  type(name_table) :: words                          ! all names, numbers, texts and symbols of the program

  integer, parameter :: p_open = 1, p_close = 2, p_index = 3, p_end_index = 4, p_begin = 5, p_end = 6, p_semicolon = 7
  integer, parameter :: p_comma = 8, p_colon = 9, p_question = 10, p_point = 11, p_arrow = 12, p_dots = 13, p_not = 14
  integer, parameter :: p_complement = 15, p_increment = 16, p_decrement = 17, p_hash = 18, p_paste = 19
  integer, parameter :: p_times = 20, p_divide = 21, p_modulo = 22, p_plus = 23, p_minus = 24, p_left = 25, p_right = 26
  integer, parameter :: p_less = 27, p_greater = 28, p_less_equal = 29, p_greater_equal = 30, p_equal = 31, p_not_equal = 32
  integer, parameter :: p_and = 33, p_xor = 34, p_or = 35, p_both = 36, p_either = 37, p_assign = 38
  ! The assignments with an operator stand in the order of the operators from * to |
  integer, parameter :: p_assign_times = 39, p_assign_right = 45, p_assign_and = 46, p_assign_or = 48
  integer, parameter :: symbol_count = 48
  character(len=3), parameter :: symbols(symbol_count) = [ &
    '(  ', ')  ', '[  ', ']  ', '{  ', '}  ', ';  ', ',  ', ':  ', '?  ', '.  ', '-> ', '...', '!  ', '~  ', '++ ', &
    '-- ', '#  ', '## ', '*  ', '/  ', '%  ', '+  ', '-  ', '<< ', '>> ', '<  ', '>  ', '<= ', '>= ', '== ', '!= ', &
    '&  ', '^  ', '|  ', '&& ', '|| ', '=  ', '*= ', '/= ', '%= ', '+= ', '-= ', '<<=', '>>=', '&= ', '^= ', '|= ']

  integer, parameter :: w_auto = 49, w_break = 50, w_case = 51, w_char = 52, w_const = 53, w_continue = 54, w_default = 55
  integer, parameter :: w_do = 56, w_double = 57, w_else = 58, w_enum = 59, w_extern = 60, w_float = 61, w_for = 62
  integer, parameter :: w_goto = 63, w_if = 64, w_int = 65, w_long = 66, w_register = 67, w_return = 68, w_short = 69
  integer, parameter :: w_signed = 70, w_sizeof = 71, w_static = 72, w_struct = 73, w_switch = 74, w_typedef = 75
  integer, parameter :: w_union = 76, w_unsigned = 77, w_void = 78, w_volatile = 79, w_while = 80, w_inline = 81
  integer, parameter :: w_restrict = 82, w_bool = 83, w_va_list = 84, w_va_start = 85, w_va_arg = 86, w_alignof = 87
  integer, parameter :: w_offsetof = 88, last_keyword = 88
  integer, parameter :: w_define = 89, w_undef = 90, w_include = 91, w_ifdef = 92, w_ifndef = 93, w_elif = 94, w_endif = 95
  integer, parameter :: w_error = 96, w_line = 97, w_pragma = 98, w_warning = 99, w_include_next = 100, w_defined = 101
  integer, parameter :: w_line_number = 102, w_file_name = 103, w_arguments = 104, w_function_name = 105, w_main = 106
  integer, parameter :: word_count = 58
  character(len=18), parameter :: word_text(word_count) = [ &
    'auto              ', 'break             ', 'case              ', 'char              ', 'const             ', &
    'continue          ', 'default           ', 'do                ', 'double            ', 'else              ', &
    'enum              ', 'extern            ', 'float             ', 'for               ', 'goto              ', &
    'if                ', 'int               ', 'long              ', 'register          ', 'return            ', &
    'short             ', 'signed            ', 'sizeof            ', 'static            ', 'struct            ', &
    'switch            ', 'typedef           ', 'union             ', 'unsigned          ', 'void              ', &
    'volatile          ', 'while             ', 'inline            ', 'restrict          ', '_Bool             ', &
    '__builtin_va_list ', '__builtin_va_start', '__builtin_va_arg  ', '__alignof__       ', '__builtin_offsetof', &
    'define            ', 'undef             ', 'include           ', 'ifdef             ', 'ifndef            ', &
    'elif              ', 'endif             ', 'error             ', 'line              ', 'pragma            ', &
    'warning           ', 'include_next      ', 'defined           ', '__LINE__          ', '__FILE__          ', &
    '__VA_ARGS__       ', '__func__          ', 'main              ']

contains

  subroutine open_words()
    integer :: i, n
    call open_names(words)
    do i = 1, symbol_count
      call enter_text(words, symbols(i)(1:len_trim(symbols(i))), n)
    end do
    do i = 1, word_count
      call enter_text(words, word_text(i)(1:len_trim(word_text(i))), n)
    end do
  end subroutine open_words

  function order_of(symbol) result(level)            ! how strongly an operator binds, 0 for other symbols
    integer, intent(in) :: symbol
    integer :: level
    select case (symbol)
    case (p_either)
      level = 1
    case (p_both)
      level = 2
    case (p_or)
      level = 3
    case (p_xor)
      level = 4
    case (p_and)
      level = 5
    case (p_equal, p_not_equal)
      level = 6
    case (p_less, p_greater, p_less_equal, p_greater_equal)
      level = 7
    case (p_left, p_right)
      level = 8
    case (p_plus, p_minus)
      level = 9
    case (p_times, p_divide, p_modulo)
      level = 10
    case default
      level = 0
    end select
  end function order_of

end module c_words
