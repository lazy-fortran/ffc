! print, read, write and the statements for files as calls of ffc_rt_transfer: begin, one call for each specifier, start, one for each
! value, finish. Then the variables that the statement sets, and the labels for errors.
module fortran_transfer
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: spelling, token, k_integer, k_name
  use names, only: enter_text
  use messages, only: accepts_all, reject, has_old_formats, has_unsigned_zeros, turns_bytes
  use fortran_values, only: write_own_box, write_table_place
  use tree, only: node, nodes, e_name, e_literal, e_implied_do, e_element, e_intrinsic, e_binary, e_parentheses
  use constant_values, only: is_control, filled_length, find_character
  use symbols, only: t_int64, &
                     is_unsigned, find_in, symbol, types, scope, entry, s_component, b_character, b_derived, b_integer, b_logical
  use rule_numbers, only: r_input_item, r_output_item, r_io_unit, r_format, r_file_unit_number, r_inquire_stmt, &
                          r_read_stmt, r_open_stmt, r_close_stmt, r_backspace_stmt, r_endfile_stmt, r_rewind_stmt, &
                          r_flush_stmt, r_wait_stmt, r_format_stmt, r_namelist_stmt, r_namelist_group_object
  use expression_types, only: list_components
  use ir, only: t_none, t_i32, t_i64, t_u64, o_local, o_address, o_constant, o_store, o_call, o_add, o_load, o_if, o_else, o_equal
  use ir_writer, only: add, add_plain, add_number, load_local, reserve_local, set_local, change_local, open_counted_loop, &
                       close_counted_loop, open_block, close_block
  use format_rules, only: found, form_comma
  use fortran_layout, only: format_text, check_format_text
  use fortran_layout, only: bytes_of, ir_type, dimension_place, d_lower, d_extent, d_stride, d_length, d_address, box_bytes, &
                            write_format, write_spelling, object
  use defined_transfer, only: find_defined_transfer, name_defined_object, name_object_at, write_defined_call
  use ir, only: o_copy_memory, o_subtract
  use fortran_values, only: has_vector, is_behind_vector, n_lock, n_unlock
  use fortran_values, only: is_hollerith, write_text_address
  use fortran_values, only: write_as, write_text, write_box, write_reference, write_address, open_address, &
                            statement_record, open_statement, close_statement, open_implied_loop, close_implied_loop, &
                            prepare, open_nest, close_nest, nest_record, prepared_count, forget, convert, add_offset, &
                            store_kind_of_box, make_constant_box, write_home, load_box_field, write_box_count
  implicit none
  private
  public :: write_transfer_statement, open_transfer_output, transfer_label, transfer_status

  ! Numbers of ffc_rt_transfer: operations, specifiers in the order of the list in open_transfer_output, types
  integer, parameter :: o_read = 1, o_write = 2, o_open = 3, o_close = 4, o_inquire = 5, o_backspace = 6, o_endfile = 7, &
                        o_rewind = 8, o_flush = 9, o_wait = 10, o_length = 11
  integer, parameter :: s_unit = 1, s_format = 2, s_list = 3, s_handled = 7, s_recl = 18, s_newunit = 23, s_iomsg = 25, &
                        s_iolength = 40, s_id = 41, s_convert = 44, s_variable_format = 45, s_old_widths = 46, &
                        s_unsigned_zeros = 47, s_share = 49, s_readonly = 50, specifiers = 50
  integer, parameter :: b_parent = 7                 ! in the description of a namelist
  logical :: is_measured = .false.                   ! inquire (iolength = n) counts the bytes
  integer :: word(specifiers), w_shared, w_noshared, w_iostat, w_err, w_end, w_eor, w_nml
  integer :: this_operation
  logical :: has_format, is_list                     ! the statement
  integer :: defined_name(4), n_set_format, n_wants_defined, n_open_defined, n_close_defined
  integer :: n_begin, n_set_number, n_set_text, n_set_wide_internal, n_set_internal, n_begin_items, n_item, n_items, &
               n_get_number, n_get_text, n_end
  integer :: n_part, n_group, n_next_object
  integer, parameter :: group_limit = 200, b_defined = 1000
  integer :: group_objects, group_type(group_limit)  ! of the present namelist: what procedures of the program read and write
  integer(int64) :: group_box(group_limit)           ! of a class object, -1: no class

  ! Labels of the last statement for an error, the end of the file and of the record. 0: none
  integer :: transfer_label(3)
  integer :: this_group                              ! the namelist group of the statement, 0: none
  integer :: group_scope                             ! where it is used
  integer(int64) :: transfer_status                  ! place of its status

contains

  subroutine open_transfer_output()
    call enter_text(spelling, 'unit', word(1))
    call enter_text(spelling, 'fmt', word(2))
    call enter_text(spelling, '*', word(3))
    call enter_text(spelling, 'advance', word(4))
    call enter_text(spelling, 'rec', word(5))
    call enter_text(spelling, 'pos', word(6))
    call enter_text(spelling, '(handled)', word(7))
    call enter_text(spelling, 'blank', word(8))
    call enter_text(spelling, 'decimal', word(9))
    call enter_text(spelling, 'delim', word(10))
    call enter_text(spelling, 'pad', word(11))
    call enter_text(spelling, 'round', word(12))
    call enter_text(spelling, 'sign', word(13))
    call enter_text(spelling, 'file', word(14))
    call enter_text(spelling, 'status', word(15))
    call enter_text(spelling, 'access', word(16))
    call enter_text(spelling, 'form', word(17))
    call enter_text(spelling, 'recl', word(18))
    call enter_text(spelling, 'position', word(19))
    call enter_text(spelling, 'action', word(20))
    call enter_text(spelling, 'encoding', word(21))
    call enter_text(spelling, 'asynchronous', word(22))
    call enter_text(spelling, 'newunit', word(23))
    call enter_text(spelling, 'size', word(24))
    call enter_text(spelling, 'iomsg', word(25))
    call enter_text(spelling, 'exist', word(26))
    call enter_text(spelling, 'opened', word(27))
    call enter_text(spelling, 'number', word(28))
    call enter_text(spelling, 'named', word(29))
    call enter_text(spelling, 'name', word(30))
    call enter_text(spelling, 'sequential', word(31))
    call enter_text(spelling, 'direct', word(32))
    call enter_text(spelling, 'stream', word(33))
    call enter_text(spelling, 'formatted', word(34))
    call enter_text(spelling, 'unformatted', word(35))
    call enter_text(spelling, 'nextrec', word(36))
    call enter_text(spelling, 'read', word(37))
    call enter_text(spelling, 'write', word(38))
    call enter_text(spelling, 'readwrite', word(39))
    call enter_text(spelling, 'iolength', word(40))
    call enter_text(spelling, 'id', word(41))
    call enter_text(spelling, 'pending', word(42))
    call enter_text(spelling, 'leading_zero', word(43))
    call enter_text(spelling, 'convert', word(s_convert))
    word(s_variable_format) = word(7)                ! these are no words of a program
    word(s_old_widths) = word(7)
    word(s_unsigned_zeros) = word(7)
    call enter_text(spelling, 'carriagecontrol', word(48))
    call enter_text(spelling, 'share', word(s_share))
    call enter_text(spelling, 'readonly', word(s_readonly))
    call enter_text(spelling, 'shared', w_shared)
    call enter_text(spelling, 'noshared', w_noshared)
    call enter_text(spelling, 'iostat', w_iostat)
    call enter_text(spelling, 'err', w_err)
    call enter_text(spelling, 'end', w_end)
    call enter_text(spelling, 'eor', w_eor)
    call enter_text(spelling, 'nml', w_nml)
    call enter_text(spelling, 'ffc_rt_transfer.begin', n_begin)
    call enter_text(spelling, 'ffc_rt_transfer.set_number', n_set_number)
    call enter_text(spelling, 'ffc_rt_transfer.set_text', n_set_text)
    call enter_text(spelling, 'ffc_rt_transfer.set_internal', n_set_internal)
    call enter_text(spelling, 'ffc_rt_transfer.set_wide_internal', n_set_wide_internal)
    call enter_text(spelling, 'ffc_rt_transfer.start', n_begin_items)
    call enter_text(spelling, 'ffc_rt_transfer.item', n_item)
    call enter_text(spelling, 'ffc_rt_transfer.items', n_items)
    call enter_text(spelling, 'ffc_rt_transfer.set_format', n_set_format)
    call enter_text(spelling, 'ffc_rt_transfer.wants_defined', n_wants_defined)
    call enter_text(spelling, 'ffc_rt_transfer.open_defined', n_open_defined)
    call enter_text(spelling, 'ffc_rt_transfer.close_defined', n_close_defined)
    call enter_text(spelling, 'read(formatted)', defined_name(1))
    call enter_text(spelling, 'read(unformatted)', defined_name(2))
    call enter_text(spelling, 'write(formatted)', defined_name(3))
    call enter_text(spelling, 'write(unformatted)', defined_name(4))
    call enter_text(spelling, 'ffc_rt_transfer.get_number', n_get_number)
    call enter_text(spelling, 'ffc_rt_transfer.get_text', n_get_text)
    call enter_text(spelling, 'ffc_rt_transfer.finish', n_end)
    call enter_text(spelling, 'ffc_rt_namelist.add_part', n_part)
    call enter_text(spelling, 'ffc_rt_namelist.transfer_group', n_group)
    call enter_text(spelling, 'ffc_rt_namelist.next_object', n_next_object)
  end subroutine open_transfer_output

  function operation_of(kind) result(operation)
    integer, intent(in) :: kind
    integer :: operation
    operation = o_write
    select case (kind)
    case (r_read_stmt)
      operation = o_read
    case (r_open_stmt)
      operation = o_open
    case (r_close_stmt)
      operation = o_close
    case (r_inquire_stmt)
      operation = o_inquire
    case (r_backspace_stmt)
      operation = o_backspace
    case (r_endfile_stmt)
      operation = o_endfile
    case (r_rewind_stmt)
      operation = o_rewind
    case (r_flush_stmt)
      operation = o_flush
    case (r_wait_stmt)
      operation = o_wait
    end select
  end function operation_of

  ! The caller jumps to the labels afterwards
  subroutine write_transfer_statement(n)
    integer, intent(in) :: n
    integer :: child, operation, handled, i, length_variable
    logical :: is_transfer, has_unit, keeps_lock
    transfer_label(1) = 0
    transfer_label(2) = 0
    transfer_label(3) = 0
    operation = operation_of(node(n)%kind)
    length_variable = 0
    is_measured = .false.
    child = node(n)%child
    if (operation == o_inquire .and. node(child)%kind > e_name - 1) then
      operation = o_length
      length_variable = child
      is_measured = .true.
    end if
    is_transfer = operation == o_read .or. operation == o_write .or. operation == o_length
    keeps_lock = length_variable > 0 .or. has_results((node(n)%child), operation)
    if (keeps_lock) call add(o_call, t_none, n_lock, 0_int64)    ! no other thread before the results are read
    call write_number(operation)
    call add(o_call, t_none, n_begin, 1_int64)
    if (turns_bytes) call set_constant(s_convert, 1)
    handled = 0
    this_group = 0
    this_operation = operation
    has_format = .false.
    is_list = .false.
    has_unit = .false.
    do while (child > 0)
      if (node(child)%kind == r_output_item .or. node(child)%kind == r_input_item) exit
      if (child /= length_variable) call write_specifier(child, operation, has_unit, handled)
      child = node(child)%next
    end do
    if (handled > 0) call set_constant(s_handled, handled)
    if (is_transfer) call add(o_call, t_none, n_begin_items, 0_int64)
    if (this_group > 0) call write_group(this_group, group_scope)
    do while (child > 0)
      call write_item(node(child)%child, operation)
      child = node(child)%next
    end do
    call open_address(transfer_status)
    call add(o_call, t_i32, n_end, 0_int64)
    call add_plain(o_store, t_i32)
    if (length_variable > 0) call fetch_number(length_variable, s_iolength)
    child = node(n)%child
    do while (child > 0)
      if (node(child)%child > 0 .and. node(child)%kind /= r_output_item .and. node(child)%kind /= r_input_item .and. &
          node(child)%kind < e_name) then
        i = 1
        do while (i <= specifiers)
          if (word(i) == token(node(child)%token)%value) exit
          i = i + 1
        end do
        call fetch_result(child, i, operation)
      end if
      child = node(child)%next
    end do
    if (keeps_lock) call add(o_call, t_none, n_unlock, 0_int64)
  end subroutine write_transfer_statement

  function has_results(first, operation) result(answer)          ! that are read behind the statement
    integer, intent(in) :: first, operation
    logical :: answer
    integer :: child, i
    answer = .false.
    child = first
    do while (child > 0)
      if (node(child)%child > 0 .and. node(child)%kind < e_name) then
        do i = 1, specifiers
          if (word(i) == token(node(child)%token)%value) then
            if (is_result(i, operation)) answer = .true.
          end if
        end do
      end if
      child = node(child)%next
    end do
  end function has_results

  function base_number(type) result(number)          ! for the library. Kind 10 has as many bytes as kind 16
    integer, intent(in) :: type
    integer :: number
    number = types(type)%base
    if (is_unsigned(type)) number = 14
    if (types(type)%kind == 10 .or. number == b_character .and. types(type)%kind == 4) number = number + 10
  end function base_number

  subroutine write_number(value)
    integer, intent(in) :: value
    call add(o_constant, t_i32, 0, int(value, int64))
  end subroutine write_number

  subroutine set_constant(which, value)
    integer, intent(in) :: which, value
    call add(o_constant, t_i64, 0, int(value, int64))
    call write_number(which)
    call add(o_call, t_none, n_set_number, 2_int64)
  end subroutine set_constant

  ! ------ Specifiers

  subroutine write_specifier(n, operation, has_unit, handled)
    integer, intent(in) :: n, operation
    logical, intent(inout) :: has_unit
    integer, intent(inout) :: handled
    integer :: child, name, i
    if (operation == o_open .and. node(n)%child == 0) then           ! the extensions of DEC without a value
      name = token(node(n)%token)%value
      if (name == word(s_readonly)) call set_constant(s_readonly, 1)
      if (name == w_shared) call set_constant(s_share, 1)
      if (name == w_noshared) call set_constant(s_share, 2)
      return
    end if
    if (node(n)%kind == r_format) then               ! print
      call write_format_of(n)
      return
    else if (node(n)%kind == r_file_unit_number .or. node(n)%kind == r_io_unit) then
      call write_unit(n)
      return
    else if (node(n)%kind >= e_name) then
      call set_value(s_unit, n)
      return
    end if
    child = node(n)%child
    if (child == 0) return
    if (node(child)%kind == r_io_unit .or. node(child)%kind == r_file_unit_number) then
      if (.not. has_unit) call write_unit(child)
      if (has_unit) call write_format_of(child)      ! the second one
      has_unit = .true.
      return
    else if (node(child)%kind == r_format) then
      call write_format_of(child)
      return
    end if
    name = token(node(n)%token)%value
    if (name == w_nml) then
      this_group = node(child)%symbol
      group_scope = node(child)%rank
      call set_constant(s_list, 2)
      return
    end if
    if (name == w_err .or. name == w_end .or. name == w_eor) then
      i = 1
      if (name == w_end) i = 2
      if (name == w_eor) i = 3
      transfer_label(i) = child
      handled = ior(handled, ishft(1, i - 1))
      return
    else if (name == w_iostat) then
      handled = 7
      return
    end if
    do i = 1, specifiers
      if (word(i) == name) exit
    end do
    if (i > specifiers) call reject(node(n)%token, 'specifier not supported here')
    if (is_result(i, operation)) return
    if (types(node(child)%type)%base == b_character) then
      call write_text(child)
      call write_number(i)
      call add(o_call, t_none, n_set_text, 3_int64)
    else
      call set_value(i, child)
    end if
  end subroutine write_specifier

  function is_result(which, operation) result(answer)            ! the statement sets the variable
    integer, intent(in) :: which, operation
    logical :: answer
    answer = which >= s_newunit .and. which < s_convert
    if (operation == o_inquire) answer = which /= s_unit .and. which /= 14 .and. which /= s_id     ! 14: file=
    if (operation == o_wait .and. which == s_id) answer = .false.
  end function is_result

  subroutine set_value(which, n)
    integer, intent(in) :: which, n
    call write_as(n, t_i64)
    call write_number(which)
    call add(o_call, t_none, n_set_number, 2_int64)
  end subroutine set_value

  subroutine write_unit(n)
    integer, intent(in) :: n
    integer :: child
    child = node(n)%child
    if (child == 0) return                           ! *
    if (types(node(child)%type)%base == b_character) then
      call write_box(child, .false.)
      if (types(node(child)%type)%kind == 4) call add(o_call, t_none, n_set_wide_internal, 1_int64)
      if (types(node(child)%type)%kind /= 4) call add(o_call, t_none, n_set_internal, 1_int64)
    else
      call set_value(s_unit, child)
    end if
  end subroutine write_unit

  subroutine write_format_of(n)
    integer, intent(in) :: n
    integer :: child, name
    integer(int64) :: length
    child = node(n)%child
    has_format = .true.
    if (has_old_formats .and. (child /= 0 .or. this_operation == o_read)) then
      if (accepts_all) call set_constant(s_old_widths, 2)
      if (.not. accepts_all) call set_constant(s_old_widths, 1)
    end if
    if (has_unsigned_zeros) call set_constant(s_unsigned_zeros, 1)
    if (child == 0) then
      is_list = .true.
      call set_constant(s_list, 1)
      return
    end if
    if (node(child)%kind == e_name) then
      if (node(child)%type == 0) then
        this_group = node(child)%symbol
        group_scope = node(child)%rank
        call set_constant(s_list, 2)
        return
      end if
    end if
    if (node(child)%kind == e_literal) then
      if (token(node(child)%token)%kind == k_integer) then
        call find_format_text(child, name, length)
        call add(o_address, t_none, name, 0_int64)
        call add(o_constant, t_i32, 0, length)
        call write_number(checked_format())
        call add(o_call, t_none, n_set_text, 3_int64)
        return
      end if
    end if
    if (node(child)%rank == 0 .and. types(node(child)%type)%base == b_character) then
      if (.not. has_function(child)) call check_constant_format(child)
    end if
    if (node(child)%rank > 0) then
      call write_box(child, .false.)
      call add(o_call, t_none, n_set_format, 1_int64)
      return
    end if
    if (types(node(child)%type)%base <= b_logical .and. node(child)%kind == e_element) then
      if (node(node(child)%child)%kind == e_name) then               ! from this element to the end of the array
        length = symbol(node(node(child)%child)%symbol)%elements*bytes_of(node(child)%type)
        if (length > 0) then
          call write_address(child)
          call write_home(node(node(child)%child)%symbol)
          call add_offset(length)
          call write_address(child)
          call add_plain(o_subtract, t_u64)
          call convert(t_u64, t_i32)
          call write_number(s_format)
          call add(o_call, t_none, n_set_text, 3_int64)
          return
        end if
      end if
    end if
    if (types(node(child)%type)%base == b_integer) then
      call write_assigned_format(child)
      return
    end if
    call write_text(child)
    if (node(child)%kind == e_literal .or. has_old_formats) then
      call write_number(checked_format())
    else
      call write_number(s_variable_format)
    end if
    call add(o_call, t_none, n_set_text, 3_int64)
  end subroutine write_format_of

  function checked_format() result(setting)          ! the format that has just been checked. With gfortran a missing comma ends the program
    integer :: setting
    setting = s_format
    if (found(form_comma) .and. .not. has_old_formats) setting = s_variable_format
  end function checked_format

  recursive function has_function(n) result(answer)  ! trim('(i0)'), which gfortran checks only when the program runs
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_intrinsic
    if (node(n)%kind /= e_binary .and. node(n)%kind /= e_parentheses) return
    answer = has_function(node(n)%child)
    if (.not. answer .and. node(n)%kind == e_binary) answer = has_function(node(node(n)%child)%next)
  end function has_function

  subroutine check_constant_format(n)
    integer, intent(in) :: n
    integer :: at, code, count
    count = filled_length(n)
    if (count < 0 .or. count > len(format_text)) return
    do at = 1, count
      call find_character(n, at, code)
      if (code < 0 .or. code > 255) return
      format_text(at:at) = achar(code)
    end do
    call check_format_text(node(n)%token, count, this_operation == o_read)
  end subroutine check_constant_format

  subroutine write_assigned_format(value)            ! print i, behind i the labels that it can have
    integer, intent(in) :: value
    integer :: child, name
    integer(int64) :: length
    child = node(value)%next
    do while (child > 0)
      call find_format_text(child, name, length)
      call write_as(value, t_i64)
      call add_number(o_equal, t_i64, int(token(node(child)%token)%value, int64))
      call open_block(o_if)
      call add(o_address, t_none, name, 0_int64)
      call add(o_constant, t_i32, 0, length)
      call write_number(checked_format())
      call add(o_call, t_none, n_set_text, 3_int64)
      call close_block()
      child = node(child)%next
    end do
  end subroutine write_assigned_format

  subroutine find_format_text(n, name, length)       ! of the statement with this label
    use fortran_tokens, only: statement_of
    use labels, only: labelled_statement
    integer, intent(in) :: n
    integer, intent(out) :: name
    integer(int64), intent(out) :: length
    integer :: i, statement
    statement = 0
    do i = 1, nodes
      if (node(i)%kind /= r_format_stmt) cycle
      if (statement_of(node(i)%token) == labelled_statement(node(n)%token)) statement = i
    end do
    if (statement == 0) call reject(node(n)%token, 'no format with this label')
    call write_format(node(node(statement)%child)%token, name, length)
  end subroutine find_format_text

  ! ------ Results

  function is_specifier(n, word) result(answer)      ! a label without a keyword has a number that can be that of a name
    integer, intent(in) :: n, word
    logical :: answer
    answer = token(node(n)%token)%kind == k_name .and. token(node(n)%token)%value == word
  end function is_specifier

  subroutine fetch_result(n, which, operation)
    integer, intent(in) :: n, which, operation
    integer :: child
    child = node(n)%child
    if (is_specifier(n, w_iostat)) then
      call write_address(child)
      call load_local(transfer_status, t_i32)
      call convert(t_i32, ir_type(node(child)%type))
      call add_plain(o_store, ir_type(node(child)%type))
      return
    end if
    if (which > specifiers) return
    if (.not. is_result(which, operation) .or. node(child)%kind < e_name .or. node(child)%type == 0) return
    if (types(node(child)%type)%base == b_character) then
      call write_text(child)
      call write_number(which)
      call add(o_call, t_none, n_get_text, 3_int64)
    else
      call fetch_number(child, which)
    end if
  end subroutine fetch_result

  subroutine fetch_number(n, which)                  ! an integer or logical variable
    integer, intent(in) :: n, which
    integer :: type
    type = ir_type(node(n)%type)
    if (which == s_newunit) then                     ! the variable keeps its value if the file cannot be opened
      call load_local(transfer_status, t_i32)
      call add_number(o_equal, t_i32, 0_int64)
      call open_block(o_if)
    end if
    call write_address(n)
    call write_number(which)
    call add(o_call, t_i64, n_get_number, 1_int64)
    call convert(t_i64, type)
    call add_plain(o_store, type)
    if (which == s_newunit) call close_block()
  end subroutine fetch_number

  ! ------ Values

  recursive subroutine write_item(n, operation)
    integer, intent(in) :: n, operation
    integer(int64) :: rest
    integer :: child, before
    type(nest_record) :: nest
    type(statement_record) :: around
    if (node(n)%kind == e_implied_do) then
      call open_implied_loop(n, rest)
      call open_statement(around)
      child = node(n)%child
      do while (.not. is_control(child))
        call write_item(child, operation)
        child = node(child)%next
      end do
      call close_statement(around)
      call close_implied_loop(n, rest)
      return
    end if
    if (types(node(n)%type)%base == b_derived) then
      if (node(n)%rank == 0) then
        call write_object(n)
        return
      end if
      before = prepared_count
      call prepare(n)
      call open_nest(n, node(n)%rank, nest)
      call write_object(n)
      call close_nest(nest)
      call forget(before)
    else if (node(n)%rank > 0 .and. operation == o_read .and. (has_vector(n) .or. is_behind_vector(n))) then
      before = prepared_count                        ! a box would be one of a copy
      call prepare(n)
      call open_nest(n, node(n)%rank, nest)
      call write_present_item(n)
      call close_nest(nest)
      call forget(before)
    else if (node(n)%rank > 0) then
      call write_box(n, .false.)
      call write_number(base_number(node(n)%type))
      call add(o_call, t_none, n_items, 2_int64)
    else
      call write_present_item(n)
    end if
  end subroutine write_item

  recursive subroutine write_present_item(n)         ! a scalar value or the present element of an array
    integer, intent(in) :: n
    integer(int64) :: length
    if (types(node(n)%type)%base == b_character) then
      if (is_hollerith(n)) then                      ! without the blanks that make it a number
        call write_text_address(n)
        call find_hollerith_length((node(n)%token), length)
        call add(o_constant, t_i64, 0, length)
      else
        call write_text(n)
        call convert(t_i32, t_i64)
      end if
      call write_number(base_number(node(n)%type))
      call add(o_call, t_none, n_item, 3_int64)
      return
    end if
    call write_reference(n)
    call add(o_constant, t_i64, 0, bytes_of(node(n)%type))
    call write_number(base_number(node(n)%type))
    call add(o_call, t_none, n_item, 3_int64)
  end subroutine write_present_item

  subroutine find_hollerith_length(t, length)        ! nh and n characters
    integer, intent(in) :: t
    integer(int64), intent(out) :: length
    integer :: digits, limit
    digits = 1
    limit = 10
    do while (token(t)%length - digits - 1 >= limit)
      digits = digits + 1
      limit = 10*limit
    end do
    length = token(t)%length - digits - 1
  end subroutine find_hollerith_length

  recursive subroutine write_object(n)               ! of a derived type, or the present element of an array of them
    integer, intent(in) :: n
    integer(int64) :: place
    integer :: s, c
    if (.not. types(node(n)%type)%is_class) then
      call open_address(place)
      call write_reference(n)
      call add_plain(o_store, t_u64)
      call write_object_at(node(n)%type, place)
      return
    end if
    call find_defined(node(n)%type, s, c)
    if (s == 0) call reject(node(n)%token, 'class needs a procedure for input and output')
    call name_defined_object(n)
    call write_defined_call(c, s, node(n)%type, n_open_defined, n_close_defined)
  end subroutine write_object

  subroutine find_defined(type, s, c)             ! the procedure of the program for this statement, 0: none
    integer, intent(in) :: type
    integer, intent(out) :: s, c
    s = 0
    c = 0
    if (this_operation == o_read .and. has_format) call find_defined_transfer(defined_name(1), type, .true., s, c)
    if (this_operation == o_read .and. .not. has_format) call find_defined_transfer(defined_name(2), type, .false., s, c)
    if (this_operation == o_write .and. has_format) call find_defined_transfer(defined_name(3), type, .true., s, c)
    if (this_operation == o_write .and. .not. has_format) call find_defined_transfer(defined_name(4), type, .false., s, c)
  end subroutine find_defined

  recursive subroutine write_object_at(type, place)           ! place: of the address of the object
    integer, intent(in) :: type
    integer(int64), intent(in) :: place
    integer :: s, c
    logical :: has_choice
    call find_defined(type, s, c)
    if (s == 0) then
      call write_components(type, place, 0_int64)
      return
    end if
    has_choice = has_format .and. .not. is_list .and. has_plain_parts(type)      ! without DT in the format it is the parts
    if (has_choice) then
      call add(o_call, t_i32, n_wants_defined, 0_int64)
      call open_block(o_if)
    end if
    call name_object_at(place, type)
    call write_defined_call(c, s, type, n_open_defined, n_close_defined)
    if (.not. has_choice) return
    call add_plain(o_else, t_none)
    call write_components(type, place, 0_int64)
    call close_block()
  end subroutine write_object_at

  recursive function has_plain_parts(type) result(answer)        ! that can be read and written on their own
    integer, intent(in) :: type
    logical :: answer
    integer :: list(200)
    integer :: count, i
    count = 0
    call list_components(types(type)%symbol, list, count)
    answer = .true.
    do i = 1, count
      if (is_no_part(list(i))) then
        answer = .false.
      else if (types(symbol(list(i))%type)%base == b_derived) then
        if (.not. has_plain_parts(symbol(list(i))%type)) answer = .false.
      end if
    end do
  end function has_plain_parts

  subroutine write_group(s, place)                   ! of a namelist: describes all variables, as they are in this scope
    integer, intent(in) :: s, place
    integer :: n, child, name, a, usual
    integer(int64) :: length
    logical :: is_here
    group_objects = 0
    has_format = .true.
    do n = 1, nodes
      if (node(n)%kind /= r_namelist_stmt .or. node(n)%symbol == 0) cycle
      is_here = .false.
      child = node(n)%child
      do while (child > 0)
        if (node(child)%kind /= r_namelist_group_object) then
          is_here = node(child)%symbol == s
        else if (is_here) then
          a = node(node(child)%child)%child
          usual = node(a)%symbol
          node(a)%symbol = own_copy(usual, place)
          call write_group_variable((a))
          node(a)%symbol = usual
        end if
        child = node(child)%next
      end do
    end do
    call write_spelling(symbol(s)%name, name, length)
    if (group_objects > 0) then
      call write_group_objects(name, length)
      return
    end if
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_i32, 0, length)
    call add(o_call, t_none, n_group, 2_int64)
  end subroutine write_group

  function own_copy(s, place) result(own)            ! the variable s in a scope: that of the directives around it
    integer, intent(in) :: s, place
    integer :: own, e, i
    own = s
    i = place
    do while (i > 0)
      if (i == symbol(s)%scope) return
      if (scope(i)%region > 0) then
        e = find_in(i, symbol(s)%name)
        if (e > 0) then
          own = entry(e)%symbol
          return
        end if
      end if
      i = scope(i)%outer
    end do
  end function own_copy

  !> The library gives one object after the other: its address, and one more than its place in group_type. 0: there is no other
  subroutine write_group_objects(name, length)
    integer, intent(in) :: name
    integer(int64), intent(in) :: length
    integer(int64) :: number, place, box
    integer :: i, s, c
    call reserve_local(8_int64, 8, number)
    call open_address(place)
    call open_address(box)
    call set_local(number, t_i64, 1_int64)
    call open_counted_loop(number)
    call add(o_local, t_none, 0, number)
    call add(o_local, t_none, 0, place)
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_i32, 0, length)
    call add(o_call, t_i64, n_next_object, 3_int64)
    call add_plain(o_store, t_i64)
    do i = 1, group_objects
      call load_local(number, t_i64)
      call add_number(o_equal, t_i64, i + 1_int64)
      call open_block(o_if)
      call find_defined(group_type(i), s, c)
      if (group_box(i) < 0) then
        call name_object_at(place, group_type(i))
      else
        call add(o_local, t_none, 0, group_box(i))
        call load_local(place, t_u64)
        call add_plain(o_store, t_u64)
        call add(o_local, t_none, 0, box)
        call add(o_local, t_none, 0, group_box(i))
        call add_plain(o_store, t_u64)
        call name_object_at(box, group_type(i))
      end if
      call write_defined_call(c, s, group_type(i), n_open_defined, n_close_defined)
      call close_block()
    end do
    call close_counted_loop(number)
  end subroutine write_group_objects

  function group_object(type) result(base)           ! 0: no procedure of the program for this type
    integer, intent(in) :: type
    integer :: base, s, c
    base = 0
    s = 0
    if (types(type)%base == b_derived) call find_defined(type, s, c)
    if (s == 0) return
    if (group_objects == group_limit) call reject(0, 'too many objects with procedures in a namelist')
    group_objects = group_objects + 1
    group_type(group_objects) = type
    group_box(group_objects) = -1
    base = b_defined + group_objects
  end function group_object

  subroutine write_group_variable(n)
    integer, intent(in) :: n
    integer(int64) :: box, place
    integer :: type, base
    type = node(n)%type
    base = group_object(type)
    if (types(type)%is_class .and. base == 0) call reject(node(n)%token, 'class needs a procedure for input and output')
    call open_address(box)
    call write_own_box(n, .false.)
    call add_plain(o_store, t_u64)
    if (base > 0) then
      call write_part((token(node(n)%token)%value), box, base, 1)
      if (types(type)%is_class) call make_class_box(n, box)
      return
    end if
    call write_part((token(node(n)%token)%value), box, base_number(type), 1)
    if (types(type)%base /= b_derived) return
    call open_address(place)
    call load_local(box, t_u64)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    call write_parts(types(type)%symbol, place, 2)
  end subroutine write_group_variable

  subroutine make_class_box(n, box)                  ! for one element
    integer, intent(in) :: n
    integer(int64), intent(in) :: box                ! place of the address of the box of all
    integer(int64) :: one
    call reserve_local(box_bytes(0, .true.), 8, one)
    call store_kind_of_box(one, 0, (node(n)%type))
    call add(o_local, t_none, 0, one + d_length)
    call load_local(box, t_u64)
    call add_offset(int(d_length, int64))
    call add_plain(o_load, t_i64)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, one + dimension_place(1, 0))
    call write_table_place(box, (node(n)%rank))
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    group_box(group_objects) = one
  end subroutine make_class_box

  subroutine write_part(word, box, base, level)      ! box: place of its address
    integer, intent(in) :: word, base, level
    integer(int64), intent(in) :: box
    integer :: name
    integer(int64) :: length
    call write_spelling(word, name, length)
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_i32, 0, length)
    call load_local(box, t_u64)
    call write_number(base)
    call write_number(level)
    call add(o_call, t_none, n_part, 5_int64)
  end subroutine write_part

  recursive subroutine write_parts(type, place, level)           ! the components. place: of the address of the first element
    integer, intent(in) :: type, level
    integer(int64), intent(in) :: place
    integer(int64) :: box, address
    integer :: e, c, base
    e = scope(symbol(type)%inner)%first
    do while (e > 0)
      c = entry(e)%symbol
      e = entry(e)%next
      if (symbol(c)%kind /= s_component .or. symbol(c)%is_fixed) cycle
      if (symbol(c)%parent > 0) then
        call make_constant_box(c, place, box)
        call write_part(symbol(c)%name, box, b_parent, level)
        call write_parts(symbol(c)%parent, place, level + 1)
        cycle
      end if
      if (object(c)%is_box .or. symbol(c)%is_procedure) call reject(symbol(c)%token, 'component not supported here')
      call open_address(address)
      call load_local(place, t_u64)
      call add_offset(symbol(c)%place)
      call add_plain(o_store, t_u64)
      call make_constant_box(c, address, box)
      base = group_object(symbol(c)%type)
      if (base > 0) then
        call write_part(symbol(c)%name, box, base, level)
        cycle
      end if
      call write_part(symbol(c)%name, box, base_number(symbol(c)%type), level)
      if (types(symbol(c)%type)%base == b_derived) call write_parts(types(symbol(c)%type)%symbol, address, level + 1)
    end do
  end subroutine write_parts

  recursive subroutine write_components(type, place, offset)     ! place: of the address of the object that contains them
    integer, intent(in) :: type
    integer(int64), intent(in) :: place, offset
    integer :: list(200)
    integer :: count, i, c
    integer(int64) :: at, rest, element
    count = 0
    call list_components(types(type)%symbol, list, count)
    do i = 1, count
      c = list(i)
      if (symbol(c)%is_fixed) cycle                  ! a parameter of the type
      at = offset + symbol(c)%place
      if (is_no_part(c)) then
        if (.not. (accepts_all .and. is_measured)) call reject(symbol(c)%token, 'component not supported here')
        call load_local(place, t_u64)                ! inquire (iolength = n) x: an address
        call add_offset(at)
        call write_number(base_number(t_int64))
        call add(o_call, t_none, n_items, 2_int64)
        cycle
      end if
      if (object(c)%is_box) then
        call write_sized_component(c, place, at)
      else if (types(symbol(c)%type)%base /= b_derived) then
        call write_flat_items(symbol(c)%type, place, at, symbol(c)%elements)
      else if (symbol(c)%rank == 0) then
        call open_address(element)
        call load_local(place, t_u64)
        call add_offset(at)
        call add_plain(o_store, t_u64)
        call write_object_at(symbol(c)%type, element)
      else
        call open_address(element)
        call load_local(place, t_u64)
        call add_offset(at)
        call add_plain(o_store, t_u64)
        call reserve_local(8_int64, 8, rest)
        call set_local(rest, t_i64, symbol(c)%elements)
        call open_counted_loop(rest)
        call write_object_at(symbol(c)%type, element)
        call change_local(element, t_u64, o_add, bytes_of(symbol(c)%type))
        call close_counted_loop(rest)
      end if
    end do
  end subroutine write_components

  function is_no_part(c) result(answer)              ! of a value that is read or written without a procedure of the program
    integer, intent(in) :: c
    logical :: answer
    answer = symbol(c)%is_procedure .or. object(c)%is_box .and. .not. symbol(c)%is_optional
  end function is_no_part

  recursive subroutine write_sized_component(c, place, at)       ! its size comes from parameters of the type: a box of its own
    integer, intent(in) :: c
    integer(int64), intent(in) :: place, at
    integer(int64) :: box, element, rest
    if (types(symbol(c)%type)%base /= b_derived) then
      call load_local(place, t_u64)
      call add_offset(at)
      call write_number(base_number(symbol(c)%type))
      call add(o_call, t_none, n_items, 2_int64)
      return
    end if
    call open_address(box)
    call load_local(place, t_u64)
    call add_offset(at)
    call add_plain(o_store, t_u64)
    call open_address(element)
    call load_local(box, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(rest)
    call write_box_count(box, symbol(c)%rank)
    call add_plain(o_store, t_i64)
    call open_counted_loop(rest)
    call write_object_at(symbol(c)%type, element)
    call change_local(element, t_u64, o_add, bytes_of(symbol(c)%type))
    call close_counted_loop(rest)
  end subroutine write_sized_component

  subroutine write_flat_items(type, place, at, elements)         ! a component as an array with one dimension
    integer, intent(in) :: type
    integer(int64), intent(in) :: place, at, elements
    integer(int64) :: box
    call reserve_local(box_bytes(1, .false.), 8, box)
    call add(o_local, t_none, 0, box)
    call load_local(place, t_u64)
    call add_offset(at)
    call add_plain(o_store, t_u64)
    call set_local(box + d_length, t_i64, bytes_of(type))
    call store_kind_of_box(box, 1, 0)
    call set_local(box + dimension_place(1, d_lower), t_i64, 1_int64)
    call set_local(box + dimension_place(1, d_extent), t_i64, elements)
    call set_local(box + dimension_place(1, d_stride), t_i64, bytes_of(type))
    call add(o_local, t_none, 0, box)
    call write_number(base_number(type))
    call add(o_call, t_none, n_items, 2_int64)
  end subroutine write_flat_items

end module fortran_transfer
