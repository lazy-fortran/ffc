! The grammar of C (N1570, 6.5 to 6.9). Statements are translated while they are read, expressions through their tree.
! Every procedure begins at its first token and ends behind its last one.
module c_parser
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to
  use ir, only: t_none, t_i32, t_i64, t_u8, t_u32, t_u64, t_f32, o_constant, o_local, o_parameter, o_load, o_store, o_return, &
                o_block, o_loop, o_if, o_else, o_end, o_branch, o_branch_if, o_label, o_jump, o_switch, o_case, o_clear_memory
  use c_words, only: words, p_open, p_close, p_index, p_end_index, p_begin, p_end, p_semicolon, p_comma, p_colon, p_question, &
                     p_point, p_arrow, p_dots, p_not, p_complement, p_increment, p_decrement, p_times, p_plus, p_minus, &
                     p_right, p_and, p_both, p_either, p_assign, p_assign_times, p_assign_or, w_auto, w_break, w_case, w_char, &
                     w_const, w_continue, w_default, w_do, w_double, w_else, w_enum, w_extern, w_float, w_for, w_goto, w_if, &
                     w_int, w_long, w_register, w_return, w_short, w_signed, w_sizeof, w_static, w_struct, w_switch, w_typedef, &
                     w_union, w_unsigned, w_void, w_volatile, w_while, w_inline, w_restrict, w_bool, w_va_list, w_va_start, &
                     w_va_arg, w_alignof, w_offsetof, last_keyword, w_function_name, w_main, order_of
  use c_tokens, only: stop_with, stop_with_name, k_end, k_name, k_number, k_character, k_text, k_symbol, message_file, &
                      message_line
  use c_numbers, only: read_integer, read_character, read_real, read_text, is_real_number
  use real_numbers, only: real_to_single
  use c_preprocessor, only: tokens, token_count
  use c_types, only: types, open_types, pointer_to, array_of, new_type, add_member, close_record, member, find_member, &
                     add_parameter, parameter_types, is_integer, is_arithmetic, is_scalar, is_record, is_pointer, promoted, &
                     stack_type, c_void, c_bool, c_char, c_i8, c_i16, c_i32, c_i64, c_u8, c_u16, c_u32, c_u64, c_f32, c_f64, &
                     g_integer, g_array, g_function, g_struct, g_union
  use c_tree, only: node, node_count, new_node, make_constant, make_load, make_address_of, make_member, make_value, convert, &
                    make_unary, make_binary, make_logical, make_choice, make_assignment, make_update, make_pair, is_constant, &
                    wrapped, add_offset, n_local, n_parameter, n_data, n_procedure, n_load, n_bits, n_call
  use ir_writer, only: code, open_procedure, close_procedure, reserve_local, local_top, add, add_plain
  use data_image, only: open_image, put_byte_in_image, write_image
  use c_output, only: uses_volatile, write_value, write_effect, write_condition, write_store
  use c_initial_values, only: put_in_image, put_bits_in_image, write_text
  use c_symbols, only: symbol, open_symbols, open_scope, close_scope, scope, enter_symbol, symbol_named, tag_named, &
                       output_name, own_name, declare_global, define_global, s_type, s_constant, s_object, s_function, s_tag
  implicit none
  private
  public :: open_parser, read_unit

  integer :: at                                      ! present token
  integer :: parameter_names(200000)                 ! of the parameters in parameter_types
  type(buffer) :: text

  integer, parameter :: s_none = 0, s_static = 1, s_extern = 2, s_typedef = 3     ! storage of a declaration

  ! The present function
  integer :: function_type, function_name, hidden    ! hidden = 1: its first parameter is the address of the result
  integer :: named_parameters
  integer :: level                                   ! open blocks of the intermediate representation
  integer :: break_level, continue_level             ! 0: none
  integer :: labels                                  ! used in this unit
  integer, parameter :: jump_limit = 5000
  integer :: jumps, jump_name(jump_limit), jump_label(jump_limit)      ! labels for goto
  logical :: jump_known(jump_limit)
  integer, parameter :: case_limit = 20000
  integer :: cases, case_label(case_limit)
  integer(int64) :: case_value(case_limit)
  integer :: switch_first, switch_type, default_label                  ! switch_type = 0: not in a switch

  ! Initial values
  integer, parameter :: i_static = 1, i_local = 2, i_count = 3
  integer :: value_way                               ! one of these
  integer(int64) :: value_base                       ! place of a local object
  logical :: inside_path                             ! .a[2].b = x: a designator goes on with the next part
  integer :: waiting                                 ! a value read too early, for the next scalar, or 0
  integer(int64) :: value_count                      ! elements of the last array

contains

  subroutine open_parser()
    call open_buffer(text, 1000)
    call open_symbols()
  end subroutine open_parser

  subroutine read_unit()
    call open_types()                                ! every unit has its own
    call open_scope()
    at = 1
    labels = 0
    node_count = 0
    switch_type = 0
    waiting = 0
    inside_path = .false.
    do while (tokens(at)%kind /= k_end)
      call note()
      if (is_symbol(p_semicolon)) then
        at = at + 1
      else
        call read_declaration(.true.)
      end if
      node_count = 0
    end do
    call close_scope()
  end subroutine read_unit

  ! ------ Tokens

  subroutine note()                                  ! place for messages
    message_file = tokens(at)%file
    message_line = tokens(at)%line
  end subroutine note

  function is_symbol(symbol) result(r)
    integer, intent(in) :: symbol
    logical :: r
    r = tokens(at)%value == symbol .and. tokens(at)%kind == k_symbol
  end function is_symbol

  function is_word(word) result(r)
    integer, intent(in) :: word
    logical :: r
    r = tokens(at)%value == word .and. tokens(at)%kind == k_name
  end function is_word

  function next_is_symbol(symbol) result(r)
    integer, intent(in) :: symbol
    logical :: r
    r = .false.
    if (at < token_count) r = tokens(at + 1)%value == symbol .and. tokens(at + 1)%kind == k_symbol
  end function next_is_symbol

  subroutine expect(symbol)
    integer, intent(in) :: symbol
    call note()
    if (.not. is_symbol(symbol)) then
      if (tokens(at)%kind == k_end) call stop_with_name('the file ends without', symbol)
      call stop_with_name('expected here:', symbol)
    end if
    at = at + 1
  end subroutine expect

  subroutine read_name(name)
    integer, intent(out) :: name
    call note()
    if (tokens(at)%kind /= k_name .or. (tokens(at)%value >= w_auto .and. tokens(at)%value <= last_keyword)) &
      call stop_with_name('a name is expected instead of', tokens(at)%value)
    name = tokens(at)%value
    at = at + 1
  end subroutine read_name

  ! ------ Declarations (6.7)

  function type_begins() result(r)
    logical :: r
    integer :: s
    r = .false.
    if (tokens(at)%kind /= k_name) return
    select case (tokens(at)%value)
    case (w_auto, w_char, w_const, w_double, w_enum, w_extern, w_float, w_int, w_long, w_register, w_short, w_signed, w_static, &
          w_struct, w_typedef, w_union, w_unsigned, w_void, w_volatile, w_inline, w_restrict, w_bool, w_va_list)
      r = .true.
    case default
      s = symbol_named(tokens(at)%value)
      if (s > 0) r = symbol(s)%kind == s_type
    end select
  end function type_begins

  recursive subroutine read_specifiers(type, storage)
    integer, intent(out) :: type, storage
    integer :: s, long, short, base
    logical :: signed, unsigned, more
    storage = s_none
    type = 0
    base = 0
    long = 0
    short = 0
    signed = .false.
    unsigned = .false.
    more = .true.
    do while (tokens(at)%kind == k_name .and. more)
      select case (tokens(at)%value)
      case (w_static)
        storage = s_static
      case (w_extern)
        storage = s_extern
      case (w_typedef)
        storage = s_typedef
      case (w_volatile)
        uses_volatile = .true.
      case (w_auto, w_register, w_const, w_inline, w_restrict)
      case (w_signed)
        signed = .true.
      case (w_unsigned)
        unsigned = .true.
      case (w_long)
        long = long + 1
      case (w_short)
        short = 1
      case (w_void, w_char, w_int, w_float, w_double, w_bool)
        base = tokens(at)%value
      case (w_va_list)
        call pointer_to(c_char, type)
      case (w_struct, w_union)
        call read_record(type)
        cycle
      case (w_enum)
        call read_enumeration(type)
        cycle
      case default
        s = 0
        if (type == 0 .and. base == 0 .and. long == 0 .and. short == 0 .and. .not. signed .and. .not. unsigned) &
          s = symbol_named(tokens(at)%value)
        more = .false.
        if (s > 0) then
          if (symbol(s)%kind == s_type) then
            type = symbol(s)%type
            more = .true.
          end if
        end if
      end select
      if (more) at = at + 1
    end do
    if (type > 0) return
    type = c_i32
    if (unsigned) type = c_u32
    if (short == 1) type = c_i16
    if (short == 1 .and. unsigned) type = c_u16
    if (long > 0) type = c_i64
    if (long > 0 .and. unsigned) type = c_u64
    if (base == w_char) then
      type = c_char
      if (signed) type = c_i8
      if (unsigned) type = c_u8
    end if
    if (base == w_void) type = c_void
    if (base == w_bool) type = c_bool
    if (base == w_float) type = c_f32
    if (base == w_double) type = c_f64
  end subroutine read_specifiers

  recursive subroutine read_record(type)             ! struct or union
    integer, intent(out) :: type
    integer :: group, name, s, base, member_type, member_name, width, storage
    integer(int64) :: number
    group = g_struct
    if (is_word(w_union)) group = g_union
    at = at + 1
    name = 0
    if (.not. is_symbol(p_begin)) call read_name(name)
    call find_tag(name, is_symbol(p_begin) .or. is_symbol(p_semicolon), s)
    if (s == 0) then
      call new_type(group, 0, type)
      if (name > 0) call enter_symbol(name, s_tag, type, s)
    else
      type = symbol(s)%type
      if (types(type)%group /= group) call stop_with_name('another kind of tag:', name)
    end if
    if (.not. is_symbol(p_begin)) return
    if (types(type)%bytes >= 0) call stop_with_name('declared twice:', name)
    at = at + 1
    do while (.not. is_symbol(p_end))
      call read_specifiers(base, storage)
      if (is_symbol(p_semicolon)) then
        if (is_record(base)) call add_member(type, 0, base, -1)            ! without a name (6.7.2.1)
      else
        do
          member_type = base
          member_name = 0
          width = -1
          if (.not. is_symbol(p_colon)) call read_declarator(base, member_name, member_type)
          if (is_symbol(p_colon)) then
            at = at + 1
            call read_constant(number)
            width = int(number)
            if (.not. is_integer(member_type) .or. width < 0 .or. width > 8*types(member_type)%bytes) &
              call stop_with('wrong bit-field')
          end if
          call add_member(type, member_name, member_type, width)
          if (.not. is_symbol(p_comma)) exit
          at = at + 1
        end do
      end if
      call expect(p_semicolon)
    end do
    at = at + 1
    call close_record(type)
  end subroutine read_record

  subroutine find_tag(name, own, s)                  ! own: only in the present scope
    integer, intent(in) :: name
    logical, intent(in) :: own
    integer, intent(out) :: s
    s = 0
    if (name > 0) s = tag_named(name)
    if (s > 0 .and. own) then
      if (symbol(s)%scope < scope) s = 0
    end if
  end subroutine find_tag

  recursive subroutine read_enumeration(type)        ! its type is unsigned int if no value is negative, as in GNU C
    integer, intent(out) :: type
    integer :: name, s, constant, first
    integer(int64) :: value
    logical :: negative
    at = at + 1
    name = 0
    if (.not. is_symbol(p_begin)) call read_name(name)
    call find_tag(name, is_symbol(p_begin), s)
    if (s > 0) then
      type = symbol(s)%type
    else
      call new_type(g_integer, 0, type)
      types(type)%on_stack = t_u32
      types(type)%bytes = 4
      types(type)%alignment = 4
      if (name > 0) call enter_symbol(name, s_tag, type, s)
    end if
    if (.not. is_symbol(p_begin)) return
    at = at + 1
    value = 0
    negative = .false.
    first = 0
    do while (.not. is_symbol(p_end))
      call read_name(name)
      if (is_symbol(p_assign)) then
        at = at + 1
        call read_constant(value)
      end if
      call enter_symbol(name, s_constant, c_i32, constant)
      if (value > 2147483647) symbol(constant)%type = c_u32
      symbol(constant)%value = value
      if (value < 0) negative = .true.
      value = value + 1
      if (.not. is_symbol(p_comma)) exit
      at = at + 1
    end do
    call expect(p_end)
    if (negative) types(type)%on_stack = t_i32
  end subroutine read_enumeration

  ! A declarator says what its name is, from the outside to the inside: int *(*f)(int) is a pointer to a function with result int *.
  ! The parts behind the parenthesis are read before those inside
  recursive subroutine read_declarator(base, name, type)
    integer, intent(in) :: base
    integer, intent(out) :: name, type
    integer :: inside, behind, depth, t
    logical :: nested
    t = base
    do while (is_symbol(p_times) .or. is_word(w_const) .or. is_word(w_volatile) .or. is_word(w_restrict))
      if (is_word(w_volatile)) uses_volatile = .true.
      if (is_symbol(p_times)) then
        inside = t
        call pointer_to(inside, t)
      end if
      at = at + 1
    end do
    name = 0
    nested = .false.
    if (is_symbol(p_open)) then
      at = at + 1
      nested = is_symbol(p_times) .or. is_symbol(p_open) .or. is_symbol(p_index)
      if (tokens(at)%kind == k_name .and. .not. type_begins()) nested = .true.
      at = at - 1
    end if
    if (.not. nested) then
      if (tokens(at)%kind == k_name) call read_name(name)
      call read_suffixes(t, type)
      return
    end if
    at = at + 1
    inside = at
    depth = 0
    do while (depth > 0 .or. .not. is_symbol(p_close))
      if (is_symbol(p_open)) depth = depth + 1
      if (is_symbol(p_close)) depth = depth - 1
      if (tokens(at)%kind == k_end) call stop_with('( without )')
      at = at + 1
    end do
    at = at + 1
    call read_suffixes(t, type)
    behind = at
    at = inside
    t = type
    call read_declarator(t, name, type)
    at = behind
  end subroutine read_declarator

  recursive subroutine read_suffixes(base, type)     ! [n] and (parameters)
    integer, intent(in) :: base
    integer, intent(out) :: type
    integer :: t
    integer(int64) :: count
    type = base
    if (is_symbol(p_index)) then
      at = at + 1
      count = -1
      if (.not. is_symbol(p_end_index)) call read_constant(count)
      call expect(p_end_index)
      call read_suffixes(base, t)
      call array_of(t, count, type)
    else if (is_symbol(p_open)) then
      at = at + 1
      call new_type(g_function, 0, t)
      call read_parameters(t)
      call read_suffixes(base, types(t)%base)
      type = t
    end if
  end subroutine read_suffixes

  recursive subroutine read_parameters(function)
    integer, intent(in) :: function
    integer, parameter :: most = 200
    integer :: names(most), list(most)
    integer :: count, i, base, type, storage
    count = 0
    types(function)%bytes = 1
    types(function)%listed = .true.
    if (is_symbol(p_close)) then
      types(function)%listed = .false.
      types(function)%open_end = .true.
    else if (.not. type_begins()) then               ! only names, their types follow (6.9.1)
      types(function)%listed = .false.
      types(function)%open_end = .true.
      do
        count = count + 1
        if (count > most) call stop_with('too many parameters')
        call read_name(names(count))
        list(count) = c_i32
        if (.not. is_symbol(p_comma)) exit
        at = at + 1
      end do
    else
      call open_scope()
      do
        if (is_symbol(p_dots)) then
          at = at + 1
          types(function)%open_end = .true.
          exit
        end if
        count = count + 1
        if (count > most) call stop_with('too many parameters')
        call read_specifiers(base, storage)
        call read_declarator(base, names(count), type)
        call parameter_type(type)
        list(count) = type
        if (.not. is_symbol(p_comma)) exit
        at = at + 1
      end do
      call close_scope()
      if (count == 1) then
        if (list(1) == c_void) count = 0
      end if
    end if
    call expect(p_close)
    do i = 1, count
      call add_parameter(function, list(i))
      parameter_names(types(function)%last) = names(i)
    end do
  end subroutine read_parameters

  subroutine parameter_type(type)                    ! arrays and functions become pointers (6.7.6.3)
    integer, intent(inout) :: type
    integer :: t
    t = type
    if (types(t)%group == g_array) call pointer_to(types(t)%base, type)
    if (types(t)%group == g_function) call pointer_to(t, type)
  end subroutine parameter_type

  recursive subroutine read_type_name(type)
    integer, intent(out) :: type
    integer :: base, storage, name
    call read_specifiers(base, storage)
    call read_declarator(base, name, type)
    if (name > 0) call stop_with('a name in a type')
  end subroutine read_type_name

  recursive subroutine read_declaration(outside)
    logical, intent(in) :: outside
    integer :: base, storage, name, type
    logical :: first
    if (type_begins() .or. outside) then
      call read_specifiers(base, storage)
    else
      call stop_with('a declaration is expected')
    end if
    first = .true.
    do while (.not. is_symbol(p_semicolon))
      call read_declarator(base, name, type)
      if (name == 0) call stop_with_name('unexpected:', tokens(at)%value)
      if (first .and. outside .and. types(type)%group == g_function .and. storage /= s_typedef) then
        if (is_symbol(p_begin) .or. type_begins()) then
          call read_function(name, type, storage)
          return
        end if
      end if
      first = .false.
      call declare(name, type, storage, outside)
      if (.not. is_symbol(p_comma)) exit
      at = at + 1
    end do
    call expect(p_semicolon)
  end subroutine read_declaration

  recursive subroutine declare(name, type, storage, outside)
    integer, intent(in) :: name, type, storage
    logical, intent(in) :: outside
    integer :: s
    logical :: has_value
    has_value = is_symbol(p_assign)
    if (storage == s_typedef) then
      call enter_symbol(name, s_type, type, s)
    else if (types(type)%group == g_function) then
      call declare_function(name, type, storage, s)
    else if (outside .or. storage == s_extern) then
      call declare_object(name, type, storage, s)
      if (has_value) then
        at = at + 1
        call read_static_value(s)
        call define_global(symbol(s)%output)
      else if (storage /= s_extern) then
        if (types(symbol(s)%type)%bytes >= 0) &
          call declare_global(symbol(s)%output, types(symbol(s)%type)%bytes, types(symbol(s)%type)%alignment)
      end if
    else
      call enter_symbol(name, s_object, type, s)
      if (storage == s_static) then
        symbol(s)%address = n_data
        call own_name(name, symbol(s)%output)
        call define_global(symbol(s)%output)
        if (has_value) at = at + 1
        if (has_value) call read_static_value(s)
        if (.not. has_value) call write_empty(s)
      else
        call declare_local(s, has_value)
      end if
    end if
  end subroutine declare

  subroutine declare_function(name, type, storage, s)
    integer, intent(in) :: name, type, storage
    integer, intent(out) :: s
    integer :: old
    old = symbol_named(name)
    if (old > 0) then
      if (symbol(old)%kind /= s_function) old = 0
    end if
    call enter_symbol(name, s_function, type, s)
    if (old > 0) then                                ! the earlier declaration can be static or know more parameters
      symbol(s)%output = symbol(old)%output
      if (types(symbol(old)%type)%listed .and. .not. types(type)%listed) symbol(s)%type = symbol(old)%type
    else if (storage == s_static) then
      call own_name(name, symbol(s)%output)
    else
      call output_name(name, symbol(s)%output)
    end if
    symbol(s)%address = n_procedure
  end subroutine declare_function

  subroutine declare_object(name, type, storage, s)        ! an object that exists once
    integer, intent(in) :: name, type, storage
    integer, intent(out) :: s
    integer :: old
    old = symbol_named(name)
    if (old > 0) then
      if (symbol(old)%kind /= s_object .or. symbol(old)%address /= n_data) old = 0
    end if
    call enter_symbol(name, s_object, type, s)
    symbol(s)%address = n_data
    if (old > 0) then
      symbol(s)%output = symbol(old)%output
      if (types(type)%bytes < 0) symbol(s)%type = symbol(old)%type
    else if (storage == s_static) then
      call own_name(name, symbol(s)%output)
    else
      call output_name(name, symbol(s)%output)
    end if
  end subroutine declare_object

  subroutine write_empty(s)
    integer, intent(in) :: s
    call open_image()
    if (types(symbol(s)%type)%bytes < 0) call stop_with_name('object without size:', symbol(s)%name)
    call write_image(symbol(s)%output, types(symbol(s)%type)%bytes, types(symbol(s)%type)%alignment)
  end subroutine write_empty

  subroutine declare_local(s, has_value)
    integer, intent(in) :: s
    logical, intent(in) :: has_value
    integer :: type, start
    integer(int64) :: place, count
    type = symbol(s)%type
    if (types(type)%group == g_array .and. types(type)%bytes < 0 .and. has_value) then
      start = at + 1                                 ! the number of elements comes from the value: read it twice
      at = start
      value_way = i_count
      call read_value(type, 0_int64)
      at = start - 1
      count = value_count
      start = type
      call array_of(types(start)%base, count, type)
      symbol(s)%type = type
    end if
    if (types(type)%bytes < 0) call stop_with_name('object without size:', symbol(s)%name)
    call reserve_local(types(type)%bytes, max(types(type)%alignment, 1), place)
    symbol(s)%address = n_local
    symbol(s)%value = place
    if (.not. has_value) return
    at = at + 1
    value_way = i_local
    value_base = place
    if (.not. is_scalar(type) .and. (is_symbol(p_begin) .or. types(type)%group == g_array)) then
      call add(o_local, t_none, 0, place)
      call add(o_constant, t_u64, 0, types(type)%bytes)
      call add_plain(o_clear_memory, t_none)
    end if
    call read_value(type, 0_int64)
  end subroutine declare_local

  subroutine read_static_value(s)
    integer, intent(in) :: s
    integer :: type, old
    type = symbol(s)%type
    value_way = i_static
    call open_image()
    call read_value(type, 0_int64)
    if (types(type)%group == g_array .and. types(type)%bytes < 0) then
      old = type
      call array_of(types(old)%base, value_count, type)
      symbol(s)%type = type
    end if
    call write_image(symbol(s)%output, types(type)%bytes, types(type)%alignment)
  end subroutine read_static_value

  ! ------ Initial values (6.7.9). Braces around the parts of an object can be left out

  recursive subroutine read_value(type, offset)
    integer, intent(in) :: type
    integer(int64), intent(in) :: offset
    integer :: n
    call note()
    if (types(type)%group == g_array) then
      call read_array_value(type, offset)
    else if (is_record(type)) then
      if (.not. is_symbol(p_begin) .and. waiting == 0 .and. .not. inside_path) then
        call read_assignment(n)                      ! a whole struct, or the value of its first part
        call make_value(n)
        waiting = n
      end if
      if (waiting > 0) then
        if (node(waiting)%type == type) then
          call put_value(type, offset, 0)
          return
        end if
      end if
      call read_record_value(type, offset)
    else
      call read_scalar_value(type, offset, 0)
    end if
  end subroutine read_value

  recursive subroutine read_scalar_value(type, offset, m)          ! m: the bit-field, or 0
    integer, intent(in) :: type, m
    integer(int64), intent(in) :: offset
    integer :: n
    logical :: braces
    if (waiting == 0) then
      braces = is_symbol(p_begin)
      if (braces) at = at + 1
      call read_assignment(n)
      call make_value(n)
      waiting = n
      if (braces) then
        if (is_symbol(p_comma)) at = at + 1
        call expect(p_end)
      end if
    end if
    call put_value(type, offset, m)
  end subroutine read_scalar_value

  subroutine put_value(type, offset, m)              ! the waiting value
    integer, intent(in) :: type, m
    integer(int64), intent(in) :: offset
    integer :: n, object, address, pointer, assignment
    integer(int64) :: old_top
    n = waiting
    waiting = 0
    select case (value_way)
    case (i_static)
      call convert(n, type)
      if (is_record(type)) call stop_with('value is not constant')
      if (m > 0) call put_bits_in_image(int(offset), member(m)%bit, member(m)%width, n)
      if (m == 0) call put_in_image(int(offset), n)
    case (i_local)
      call pointer_to(type, pointer)
      call new_node(n_local, pointer, 0, 0, address)
      node(address)%value = value_base + offset
      call new_node(n_load, type, address, 0, object)
      if (m > 0) then
        node(object)%kind = n_bits
        node(object)%value = m
      end if
      call make_assignment(object, n, assignment)
      old_top = local_top
      call write_effect(assignment)
      local_top = old_top
    end select
    node_count = 0
  end subroutine put_value

  recursive subroutine read_array_value(type, offset)
    integer, intent(in) :: type
    integer(int64), intent(in) :: offset
    integer :: element
    integer(int64) :: i, highest, count
    logical :: braces, path
    element = types(type)%base
    count = types(type)%count
    path = inside_path
    inside_path = .false.
    braces = is_symbol(p_begin) .and. waiting == 0
    if (types(element)%group == g_integer .and. types(element)%bytes == 1 .and. waiting == 0 .and. .not. path) then
      if (braces) at = at + 1
      if (tokens(at)%kind == k_text) then
        call read_text_value(type, offset)
        if (braces .and. is_symbol(p_comma)) at = at + 1
        if (braces) call expect(p_end)
        return
      end if
      if (braces) at = at - 1
    end if
    if (.not. braces .and. count < 0) call stop_with('{ is expected')
    if (braces) at = at + 1
    i = 0
    highest = 0
    do
      if (braces) then
        if (is_symbol(p_end)) exit
        if (is_symbol(p_index)) path = .true.
      end if
      if (path) then
        path = .false.
        call expect(p_index)
        call read_constant(i)
        call expect(p_end_index)
        call end_designator()
      end if
      if (count >= 0 .and. i >= count) then
        if (braces) call stop_with('too many values')
        exit
      end if
      call read_value(element, offset + i*types(element)%bytes)
      i = i + 1
      highest = max(highest, i)
      if (.not. is_symbol(p_comma)) exit
      if (.not. braces .and. (i == count .or. next_ends_part())) exit
      at = at + 1
    end do
    if (braces) call expect(p_end)
    value_count = highest
  end subroutine read_array_value

  subroutine end_designator()
    if (is_symbol(p_assign)) then
      at = at + 1
    else
      inside_path = is_symbol(p_index) .or. is_symbol(p_point)
    end if
  end subroutine end_designator

  function next_ends_part() result(r)                ! behind the comma the braces around this part go on
    logical :: r
    r = next_is_symbol(p_end) .or. next_is_symbol(p_index) .or. next_is_symbol(p_point)
  end function next_ends_part

  subroutine read_text_value(type, offset)
    integer, intent(in) :: type
    integer(int64), intent(in) :: offset
    integer :: i, one
    integer(int64) :: room
    call read_texts(one)
    room = types(type)%count
    value_count = text%length + 1
    if (room < 0) room = value_count
    do i = 1, int(min(room, int(text%length, int64)))
      if (value_way == i_static) call put_byte_in_image(int(offset) + i - 1, ichar(text%c(i)))
      if (value_way == i_local) then
        if (ichar(text%c(i)) == 0) cycle
        call add(o_local, t_none, 0, value_base + offset + i - 1)
        call add(o_constant, t_u8, 0, int(ichar(text%c(i)), int64))
        call add_plain(o_store, t_u8)
      end if
    end do
  end subroutine read_text_value

  recursive subroutine read_record_value(type, offset)
    integer, intent(in) :: type
    integer(int64), intent(in) :: offset
    integer :: m, name
    integer(int64) :: inner
    logical :: braces, path
    path = inside_path
    inside_path = .false.
    braces = is_symbol(p_begin) .and. waiting == 0
    if (braces) at = at + 1
    m = types(type)%first
    do
      if (braces) then
        if (is_symbol(p_end)) exit
        if (is_symbol(p_point)) path = .true.
      end if
      inner = 0
      if (path) then
        path = .false.
        call expect(p_point)
        call read_name(name)
        call find_member(type, name, m, inner)
        if (m == 0) call stop_with_name('no such member:', name)
        inner = inner - member(m)%offset
        call end_designator()
      end if
      do while (m > 0)                               ! bit-fields without a name have no value
        if (member(m)%name > 0 .or. is_record(member(m)%type)) exit
        m = member(m)%next
      end do
      if (m == 0) then
        if (braces) call stop_with('too many values')
        exit
      end if
      if (member(m)%width > 0) then
        call read_scalar_value(member(m)%type, offset + member(m)%offset + inner, m)
      else
        call read_value(member(m)%type, offset + inner + member(m)%offset)
      end if
      m = member(m)%next
      if (types(type)%group == g_union) m = 0
      if (.not. is_symbol(p_comma)) exit
      if (.not. braces .and. (m == 0 .or. next_ends_part())) exit
      at = at + 1
    end do
    if (braces) call expect(p_end)
  end subroutine read_record_value

  ! ------ Functions (6.9.1)

  subroutine read_function(name, type, storage)
    integer, intent(in) :: name, type, storage
    integer :: s, i, p, first, base, own_type, own_name_of, own_storage
    call declare_function(name, type, storage, s)
    call define_global(symbol(s)%output)
    function_type = type
    function_name = name
    named_parameters = types(type)%last - types(type)%first + 1
    if (types(type)%first == 0) named_parameters = 0
    first = types(type)%first
    if (types(types(type)%base)%bytes < 0 .and. types(type)%base /= c_void) call stop_with('result without size')
    do while (.not. is_symbol(p_begin))              ! the types of parameters given by name only
      call read_specifiers(base, own_storage)
      do
        call read_declarator(base, own_name_of, own_type)
        call parameter_type(own_type)
        do i = first, first + named_parameters - 1
          if (parameter_names(i) == own_name_of) parameter_types(i) = own_type
        end do
        if (.not. is_symbol(p_comma)) exit
        at = at + 1
      end do
      call expect(p_semicolon)
    end do
    call open_procedure(symbol(s)%output)
    level = 0
    break_level = 0
    continue_level = 0
    jumps = 0
    cases = 0
    hidden = 0
    if (is_record(types(type)%base)) hidden = 1
    call open_scope()
    do i = 0, named_parameters - 1
      if (parameter_names(first + i) == 0) call stop_with('parameter without a name')
      call enter_symbol(parameter_names(first + i), s_object, parameter_types(first + i), p)
      symbol(p)%address = n_parameter
      symbol(p)%value = i + hidden
    end do
    call read_block(.false.)
    call close_scope()
    if (name == w_main) then
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_return, t_i32)
    end if
    call close_procedure()
    do i = 1, jumps
      if (.not. jump_known(i)) call stop_with_name('goto without label:', jump_name(i))
    end do
  end subroutine read_function

  ! ------ Statements (6.8)

  recursive subroutine read_block(own_scope)
    logical, intent(in) :: own_scope
    integer(int64) :: old_top
    old_top = local_top
    call expect(p_begin)
    if (own_scope) call open_scope()
    do while (.not. is_symbol(p_end))
      if (tokens(at)%kind == k_end) call stop_with('the file ends in a block')
      call note()
      if (type_begins() .and. .not. next_is_symbol(p_colon)) then
        call read_declaration(.false.)
        node_count = 0
      else
        call read_statement()
      end if
    end do
    at = at + 1
    if (own_scope) call close_scope()
    local_top = old_top
  end subroutine read_block

  subroutine open_level(code)
    integer, intent(in) :: code
    call add_plain(code, t_none)
    level = level + 1
  end subroutine open_level

  subroutine close_level()
    call add_plain(o_end, t_none)
    level = level - 1
  end subroutine close_level

  subroutine branch(code, target)                    ! out of the block with this level
    integer, intent(in) :: code, target
    call add(code, t_none, 0, int(level - target, int64))
  end subroutine branch

  subroutine new_label(label)
    integer, intent(out) :: label
    labels = labels + 1
    label = labels
  end subroutine new_label

  recursive subroutine read_statement()
    integer :: n, s, label
    integer(int64) :: old_top
    call note()
    node_count = 0
    old_top = local_top
    if (is_symbol(p_begin)) then
      call read_block(.true.)
      return
    end if
    if (is_symbol(p_semicolon)) then
      at = at + 1
      return
    end if
    if (tokens(at)%kind == k_name) then
      if (next_is_symbol(p_colon) .and. tokens(at)%value > last_keyword) then
        call find_jump(tokens(at)%value, s)
        if (jump_known(s)) call stop_with_name('label defined twice:', tokens(at)%value)
        jump_known(s) = .true.
        call add(o_label, t_none, jump_label(s), 0_int64)
        at = at + 2
        if (.not. is_symbol(p_end)) call read_statement()
        return
      end if
      select case (tokens(at)%value)
      case (w_if)
        call read_if()
        return
      case (w_while, w_do, w_for)
        call read_loop()
        local_top = old_top
        return
      case (w_switch)
        call read_switch()
        local_top = old_top
        return
      case (w_case, w_default)
        call read_case()
        return
      case (w_break)
        if (break_level == 0) call stop_with('break outside of a loop')
        call branch(o_branch, break_level)
        at = at + 1
        call expect(p_semicolon)
        return
      case (w_continue)
        if (continue_level == 0) call stop_with('continue outside of a loop')
        call branch(o_branch, continue_level)
        at = at + 1
        call expect(p_semicolon)
        return
      case (w_goto)
        at = at + 1
        call read_name(n)
        call find_jump(n, s)
        label = jump_label(s)
        call add(o_jump, t_none, label, 0_int64)
        call expect(p_semicolon)
        return
      case (w_return)
        call read_return()
        local_top = old_top
        return
      end select
    end if
    call read_expression(n)
    call write_effect(n)
    call expect(p_semicolon)
    local_top = old_top
  end subroutine read_statement

  subroutine find_jump(name, s)
    integer, intent(in) :: name
    integer, intent(out) :: s
    do s = 1, jumps
      if (jump_name(s) == name) return
    end do
    if (jumps == jump_limit) call stop_with('too many labels')
    jumps = jumps + 1
    s = jumps
    jump_name(s) = name
    jump_known(s) = .false.
    call new_label(jump_label(s))
  end subroutine find_jump

  subroutine read_return()
    integer :: n, type
    at = at + 1
    type = types(function_type)%base
    if (is_symbol(p_semicolon)) then
      call add_plain(o_return, t_none)
    else
      call read_expression(n)
      call make_value(n)
      if (type == c_void) then
        call write_effect(n)
        call add_plain(o_return, t_none)
      else if (is_record(type)) then
        if (node(n)%type /= type) call stop_with('result of another type')
        call add(o_parameter, t_none, 0, 0_int64)
        call add_plain(o_load, t_u64)
        call write_value(n)
        call write_store(type)
        call add_plain(o_return, t_none)
      else
        call convert(n, type)
        call write_value(n)
        call add_plain(o_return, stack_type(type))
      end if
    end if
    call expect(p_semicolon)
  end subroutine read_return

  recursive subroutine read_condition(n)             ! in parentheses
    integer, intent(out) :: n
    call expect(p_open)
    call read_expression(n)
    call make_value(n)
    call expect(p_close)
  end subroutine read_condition

  ! Leaves the block with this level if the condition is false
  subroutine leave_unless(n, target)
    integer, intent(in) :: n, target
    integer :: opposite
    if (is_constant(n)) then
      if (node(n)%value == 0) call branch(o_branch, target)
      return
    end if
    opposite = n
    call make_unary(p_not, opposite)
    call write_condition(opposite)
    call branch(o_branch_if, target)
  end subroutine leave_unless

  recursive subroutine read_if()
    integer :: n
    at = at + 1
    call read_condition(n)
    call write_condition(n)
    call open_level(o_if)
    call read_statement()
    if (is_word(w_else)) then
      at = at + 1
      call add_plain(o_else, t_none)
      call read_statement()
    end if
    call close_level()
  end subroutine read_if

  ! block                     break leaves this one
  !   loop
  !     condition of while and for
  !     block                 continue leaves this one
  !       statement
  !     end
  !     step of for, condition of do
  recursive subroutine read_loop()
    integer :: kind, n, old_break, old_continue, outer, step, behind
    logical :: scoped
    old_break = break_level
    old_continue = continue_level
    kind = tokens(at)%value
    at = at + 1
    scoped = .false.
    step = 0
    if (kind == w_for) then
      call expect(p_open)
      if (type_begins()) then
        scoped = .true.
        call open_scope()
        call read_declaration(.false.)
      else
        if (.not. is_symbol(p_semicolon)) then
          call read_expression(n)
          call write_effect(n)
        end if
        call expect(p_semicolon)
      end if
    end if
    call open_level(o_block)
    outer = level
    call open_level(o_loop)
    if (kind == w_while) then
      call read_condition(n)
      call leave_unless(n, outer)
    else if (kind == w_for) then
      if (.not. is_symbol(p_semicolon)) then
        call read_expression(n)
        call make_value(n)
        call leave_unless(n, outer)
      end if
      call expect(p_semicolon)
      step = at                                      ! it is translated behind the statement
      call skip_step()
    end if
    call open_level(o_block)
    break_level = outer
    continue_level = level
    call read_statement()
    call close_level()
    break_level = old_break
    continue_level = old_continue
    if (kind == w_do) then
      if (.not. is_word(w_while)) call stop_with('do without while')
      at = at + 1
      call read_condition(n)
      call expect(p_semicolon)
      if (is_constant(n)) then
        if (node(n)%value /= 0) call branch(o_branch, level)
      else
        call write_condition(n)
        call branch(o_branch_if, level)
      end if
    else
      if (step > 0) then
        behind = at
        at = step
        if (.not. is_symbol(p_close)) then
          node_count = 0
          call read_expression(n)
          call write_effect(n)
        end if
        at = behind
      end if
      call branch(o_branch, level)
    end if
    call close_level()
    call close_level()
    if (scoped) call close_scope()
  end subroutine read_loop

  subroutine skip_step()                             ! to the end of for (...)
    integer :: depth
    depth = 0
    do while (depth > 0 .or. .not. is_symbol(p_close))
      if (is_symbol(p_open)) depth = depth + 1
      if (is_symbol(p_close)) depth = depth - 1
      if (tokens(at)%kind == k_end) call stop_with('( without )')
      at = at + 1
    end do
    at = at + 1
  end subroutine skip_step

  ! The statement of a switch comes first, because the cases are known only behind it
  recursive subroutine read_switch()
    integer :: n, type, table, old_break, old_first, old_type, old_default, i
    integer(int64) :: place
    at = at + 1
    call read_condition(n)
    type = promoted(node(n)%type)
    if (.not. is_integer(type)) call stop_with('switch needs an integer')
    call convert(n, type)
    call reserve_local(8_int64, 8, place)
    call add(o_local, t_none, 0, place)
    call write_value(n)
    call add_plain(o_store, stack_type(type))
    old_break = break_level
    old_first = switch_first
    old_type = switch_type
    old_default = default_label
    call new_label(table)
    call open_level(o_block)
    break_level = level
    switch_first = cases + 1
    switch_type = type
    default_label = 0
    call add(o_jump, t_none, table, 0_int64)
    call read_statement()
    call branch(o_branch, level)
    call add(o_label, t_none, table, 0_int64)
    call add(o_local, t_none, 0, place)
    call add_plain(o_load, stack_type(type))
    call add(o_switch, t_none, 0, int(cases - switch_first + 1, int64))
    do i = switch_first, cases
      call add(o_case, t_none, case_label(i), case_value(i))
    end do
    if (default_label > 0) call add(o_jump, t_none, default_label, 0_int64)
    call close_level()
    cases = switch_first - 1
    break_level = old_break
    switch_first = old_first
    switch_type = old_type
    default_label = old_default
  end subroutine read_switch

  recursive subroutine read_case()                   ! the cases are kept in the order of their values
    integer :: i, label
    integer(int64) :: value
    if (switch_type == 0) call stop_with('case outside of switch')
    call new_label(label)
    if (is_word(w_default)) then
      at = at + 1
      if (default_label > 0) call stop_with('second default')
      default_label = label
    else
      at = at + 1
      call read_constant(value)
      value = wrapped(value, stack_type(switch_type))
      if (cases == case_limit) call stop_with('too many cases')
      i = cases
      do while (i >= switch_first)
        if (case_value(i) <= value) exit
        case_value(i + 1) = case_value(i)
        case_label(i + 1) = case_label(i)
        i = i - 1
      end do
      if (i >= switch_first) then
        if (case_value(i) == value) call stop_with('case appears twice')
      end if
      case_value(i + 1) = value
      case_label(i + 1) = label
      cases = cases + 1
    end if
    call expect(p_colon)
    call add(o_label, t_none, label, 0_int64)
    if (.not. is_symbol(p_end)) call read_statement()
  end subroutine read_case

  ! ------ Expressions (6.5). The result can be an object, make_value turns it into a value

  recursive subroutine read_constant(value)
    integer(int64), intent(out) :: value
    integer :: n
    call read_choice(n)
    call make_value(n)
    if (.not. is_constant(n) .or. .not. is_integer(node(n)%type)) call stop_with('an integer constant is expected')
    value = node(n)%value
  end subroutine read_constant

  recursive subroutine read_expression(n)
    integer, intent(out) :: n
    integer :: a, b
    call read_assignment(n)
    do while (is_symbol(p_comma))
      at = at + 1
      a = n
      call read_assignment(b)
      call make_value(b)
      call make_pair(a, b, n)
    end do
  end subroutine read_expression

  recursive subroutine read_assignment(n)
    integer, intent(out) :: n
    integer :: symbol, a, b
    call read_choice(n)
    if (tokens(at)%kind /= k_symbol) return
    symbol = tokens(at)%value
    if (symbol < p_assign .or. symbol > p_assign_or) return
    call note()
    at = at + 1
    a = n
    call read_assignment(b)
    call make_value(b)
    if (symbol == p_assign) then
      call make_assignment(a, b, n)
    else
      symbol = symbol - p_assign_times + p_times
      if (symbol > p_right) symbol = symbol - p_right - 1 + p_and
      call make_update(symbol, a, b, .false., n)
    end if
  end subroutine read_assignment

  recursive subroutine read_choice(n)
    integer, intent(out) :: n
    integer :: condition, yes, no
    call read_binary(1, n)
    if (.not. is_symbol(p_question)) return
    condition = n
    call make_value(condition)
    at = at + 1
    call read_expression(yes)
    call make_value(yes)
    call expect(p_colon)
    call read_choice(no)
    call make_value(no)
    call make_choice(condition, yes, no, n)
  end subroutine read_choice

  recursive subroutine read_binary(lowest, n)
    integer, intent(in) :: lowest
    integer, intent(out) :: n
    integer :: symbol, order, a, b
    call read_cast(n)
    do
      if (tokens(at)%kind /= k_symbol) return
      symbol = tokens(at)%value
      order = order_of(symbol)
      if (order < lowest) return
      at = at + 1
      a = n
      call make_value(a)
      call read_binary(order + 1, b)
      call make_value(b)
      if (symbol == p_both .or. symbol == p_either) then
        call make_logical(symbol, a, b, n)
      else
        call make_binary(symbol, a, b, n)
      end if
    end do
  end subroutine read_binary

  recursive subroutine read_cast(n)
    integer, intent(out) :: n
    integer :: type
    logical :: cast
    cast = .false.
    if (is_symbol(p_open)) then
      at = at + 1
      cast = type_begins()
      at = at - 1
    end if
    if (.not. cast) then
      call read_unary(n)
      return
    end if
    at = at + 1
    call read_type_name(type)
    call expect(p_close)
    if (is_symbol(p_begin)) call stop_with('( type ) { ... } is not translated')
    call read_cast(n)
    call make_value(n)
    if (is_record(type) .and. node(n)%type == type) return
    call convert(n, type)
  end subroutine read_cast

  recursive subroutine read_unary(n)
    integer, intent(out) :: n
    integer :: symbol, a, one, type
    integer(int64) :: bytes
    if (tokens(at)%kind == k_name) then
      if (tokens(at)%value == w_sizeof .or. tokens(at)%value == w_alignof) then
        symbol = tokens(at)%value
        at = at + 1
        call read_operand_type(type)
        bytes = types(type)%bytes
        if (symbol == w_alignof) bytes = types(type)%alignment
        if (type == c_void) bytes = 1
        if (bytes < 0) call stop_with('sizeof of a type without size')
        call make_constant(bytes, c_u64, n)
        return
      end if
    end if
    if (tokens(at)%kind == k_symbol) then
      symbol = tokens(at)%value
      select case (symbol)
      case (p_increment, p_decrement)
        at = at + 1
        call read_unary(a)
        call make_constant(1_int64, c_i32, one)
        call make_update(p_plus + symbol - p_increment, a, one, .false., n)
        return
      case (p_and)
        at = at + 1
        call read_cast(n)
        call make_address_of(n)
        return
      case (p_times)
        at = at + 1
        call read_cast(a)
        call make_value(a)
        call make_load(a, n)
        return
      case (p_plus, p_minus, p_complement, p_not)
        at = at + 1
        call read_cast(n)
        call make_value(n)
        call make_unary(symbol, n)
        return
      end select
    end if
    call read_postfix(n)
  end subroutine read_unary

  recursive subroutine read_operand_type(type)       ! of sizeof
    integer, intent(out) :: type
    integer :: n
    logical :: named
    named = .false.
    if (is_symbol(p_open)) then
      at = at + 1
      named = type_begins()
      if (.not. named) at = at - 1
    end if
    if (named) then
      call read_type_name(type)
      call expect(p_close)
    else
      call read_unary(n)
      type = node(n)%type
      if (node(n)%kind == n_bits) call stop_with('sizeof of a bit-field')
    end if
  end subroutine read_operand_type

  recursive subroutine read_postfix(n)
    integer, intent(out) :: n
    integer :: symbol, a, b, name
    call read_primary(n)
    do while (tokens(at)%kind == k_symbol)
      symbol = tokens(at)%value
      select case (symbol)
      case (p_index)
        a = n
        call make_value(a)
        call read_index(a, n)
      case (p_open)
        call read_call(n)
      case (p_point, p_arrow)
        at = at + 1
        a = n
        if (symbol == p_arrow) then
          call make_value(a)
          b = a
          call make_load(b, a)
        end if
        call note()
        if (tokens(at)%kind /= k_name) call stop_with('name of a member is expected')
        name = tokens(at)%value
        at = at + 1
        call make_member(a, name, n)
      case (p_increment, p_decrement)
        at = at + 1
        a = n
        call make_constant(1_int64, c_i32, b)
        call make_update(p_plus + symbol - p_increment, a, b, .true., n)
      case default
        return
      end select
    end do
  end subroutine read_postfix

  recursive subroutine read_index(array, n)          ! array[...]
    integer, intent(in) :: array
    integer, intent(out) :: n
    integer :: i, address
    call expect(p_index)
    call read_expression(i)
    call make_value(i)
    call expect(p_end_index)
    call make_binary(p_plus, array, i, address)
    call make_load(address, n)
  end subroutine read_index

  recursive subroutine read_call(n)                  ! n: the function, then the call
    integer, intent(inout) :: n
    integer :: function, type, argument, first, last, parameter
    function = n
    call make_value(function)
    if (.not. is_pointer(node(function)%type)) call stop_with('no function')
    type = types(node(function)%type)%base
    if (types(type)%group /= g_function) call stop_with('no function')
    at = at + 1
    first = 0
    last = 0
    parameter = types(type)%first
    do while (.not. is_symbol(p_close))
      call read_assignment(argument)
      call make_value(argument)
      if (types(type)%listed .and. parameter > 0 .and. parameter <= types(type)%last) then
        if (.not. is_record(parameter_types(parameter))) call convert(argument, parameter_types(parameter))
        if (node(argument)%type /= parameter_types(parameter)) call stop_with('argument of another type')
        parameter = parameter + 1
      else
        if (types(type)%listed .and. .not. types(type)%open_end) call stop_with('too many arguments')
        if (is_arithmetic(node(argument)%type)) then
          if (node(argument)%type == c_f32) call convert(argument, c_f64)
          call convert(argument, promoted(node(argument)%type))
        end if
      end if
      if (last > 0) node(last)%next = argument
      if (first == 0) first = argument
      last = argument
      if (.not. is_symbol(p_comma)) exit
      at = at + 1
    end do
    if (types(type)%listed .and. parameter > 0 .and. parameter <= types(type)%last) call stop_with('too few arguments')
    call expect(p_close)
    call new_node(n_call, types(type)%base, function, first, n)
  end subroutine read_call

  subroutine read_texts(one)                       ! one or more texts to the buffer text. one: the only one, or 0
    integer, intent(out) :: one
    text%length = 0
    one = tokens(at)%value
    do while (tokens(at)%kind == k_text)
      if (one /= tokens(at)%value .or. text%length > 0) one = 0
      call read_text(tokens(at)%value, text)
      at = at + 1
    end do
  end subroutine read_texts

  recursive subroutine read_primary(n)
    integer, intent(out) :: n
    integer :: type, name
    integer(int64) :: value, single
    logical :: correct
    call note()
    select case (tokens(at)%kind)
    case (k_number)
      if (is_real_number(tokens(at)%value)) then
        call read_real(tokens(at)%value, value, type, correct)
        if (type == t_f32) then
          call real_to_single(value, single)
          value = single
          type = c_f32
        else
          type = c_f64
        end if
      else
        call read_integer(tokens(at)%value, value, type, correct)
        select case (type)
        case (t_i32)
          type = c_i32
        case (t_u32)
          type = c_u32
        case (t_i64)
          type = c_i64
        case default
          type = c_u64
        end select
      end if
      if (.not. correct) call stop_with_name('wrong number:', tokens(at)%value)
      call make_constant(value, type, n)
      at = at + 1
    case (k_character)
      call read_character(tokens(at)%value, value)
      call make_constant(value, c_i32, n)
      at = at + 1
    case (k_text)
      call read_texts(name)
      call make_text(name, n)
    case (k_name)
      call read_named(n)
    case default
      if (.not. is_symbol(p_open)) call stop_with_name('unexpected:', tokens(at)%value)
      at = at + 1
      if (is_symbol(p_begin)) call stop_with('({ ... }) is not translated')
      call read_expression(n)
      call expect(p_close)
    end select
  end subroutine read_primary

  subroutine make_text(one, n)                     ! an array of characters with the bytes of text
    integer, intent(in) :: one
    integer, intent(out) :: n
    integer :: type, pointer, address, name
    call array_of(c_char, int(text%length + 1, int64), type)
    call pointer_to(type, pointer)
    call write_text(one, text, name)
    call new_node(n_data, pointer, 0, 0, address)
    node(address)%name = name
    call make_load(address, n)
  end subroutine make_text

  recursive subroutine read_named(n)
    integer, intent(out) :: n
    integer :: name, s, type, address, pointer
    name = tokens(at)%value
    select case (name)
    case (w_va_start, w_va_arg, w_offsetof)
      call read_builtin(n)
      return
    case (w_function_name)
      at = at + 1
      text%length = 0
      call name_to_text(function_name)
      call make_text(0, n)
      return
    end select
    s = symbol_named(name)
    if (s == 0 .and. next_is_symbol(p_open)) then    ! a function used without a declaration, as in C90
      call new_type(g_function, c_i32, type)
      types(type)%bytes = 1
      types(type)%open_end = .true.
      call declare_function(name, type, s_none, s)
    end if
    if (s == 0) call stop_with_name('not declared:', name)
    call read_name(name)
    select case (symbol(s)%kind)
    case (s_constant)
      call make_constant(symbol(s)%value, symbol(s)%type, n)
      return
    case (s_type)
      call stop_with_name('unexpected type:', name)
    end select
    type = symbol(s)%type
    call pointer_to(type, pointer)
    if (symbol(s)%address == n_parameter .and. is_record(type)) then   ! the parameter is the address of the copy
      call pointer_to(types(type)%pointer, pointer)
    end if
    call new_node(symbol(s)%address, pointer, 0, 0, address)
    node(address)%value = symbol(s)%value
    node(address)%name = symbol(s)%output
    if (symbol(s)%address == n_data .or. symbol(s)%address == n_procedure) call declare_global(symbol(s)%output, -1_int64, 1)
    call make_load(address, n)
    if (symbol(s)%address == n_parameter .and. is_record(type)) then
      address = n
      call make_load(address, n)
    end if
  end subroutine read_named

  subroutine name_to_text(name)
    integer, intent(in) :: name
    integer :: i
    do i = words%first(name), words%first(name + 1) - 1
      call put_byte_to(text, ichar(words%text%c(i)))
    end do
  end subroutine name_to_text

  recursive subroutine read_builtin(n)
    integer, intent(out) :: n
    integer :: kind, list, type, value, pointer, name, address
    kind = tokens(at)%value
    at = at + 1
    call expect(p_open)
    if (kind == w_offsetof) then
      call read_type_name(type)
      call expect(p_comma)
      call pointer_to(type, pointer)
      call make_constant(0_int64, pointer, address)
      call make_load(address, n)
      call read_name(name)
      value = n
      call make_member(value, name, n)
      do while (is_symbol(p_point) .or. is_symbol(p_index))
        value = n
        if (is_symbol(p_index)) then
          call make_value(value)
          call read_index(value, n)
        else
          at = at + 1
          call read_name(name)
          call make_member(value, name, n)
        end if
      end do
      call make_address_of(n)
      call convert(n, c_u64)
      call expect(p_close)
      return
    end if
    call read_assignment(list)
    call expect(p_comma)
    if (kind == w_va_start) then                     ! list = address behind the last parameter with a name
      call read_assignment(value)
      call new_node(n_parameter, node(list)%type, 0, 0, address)
      node(address)%value = named_parameters + hidden
      call make_assignment(list, address, n)
      call convert(n, c_void)
    else                                             ! list = list + 8, the argument stands before it
      call read_type_name(type)
      call make_constant(8_int64, c_i32, value)
      call make_update(p_plus, list, value, .false., address)
      call pointer_to(type, pointer)
      if (is_record(type)) call pointer_to(types(type)%pointer, pointer)
      call add_offset(address, -8_int64, pointer, value)
      call make_load(value, n)
      if (is_record(type)) then
        value = n
        call make_load(value, n)
      end if
    end if
    call expect(p_close)
  end subroutine read_builtin

end module c_parser
