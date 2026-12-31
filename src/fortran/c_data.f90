! Data that C knows by a name, if the first line has links(c): variables and common blocks with bind(c), and other common blocks whose
! name C uses. If there are any, the data of the program stand in the section .bss of the object file, not in memory from the system.
module c_data
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_text, put_byte_to, put_hexadecimal
  use names, only: put_name, enter_text, enter_name
  use fortran_tokens, only: spelling, token, statement_of, symbol_code
  use messages, only: reject
  use tree, only: node, nodes
  use rule_numbers, only: r_language_binding_spec, r_bind_entity
  use symbols, only: symbol, symbols_used, s_variable
  use fortran_layout, only: storage, group, find_label
  use shared_storage, only: blocks, block_name, block_first, block_binding, is_same_binding
  use ir, only: code_list, o_data, o_zeros, o_end_data
  use a2_output, only: leave_out_data
  use a2_lines, only: distance_behind_data, add_foreign_data, foreign_limit
  implicit none
  private
  public :: write_commons, find_c_data, write_c_data, data_name, data_count

  integer, parameter :: limit = 5000
  integer :: data_name(limit), data_count            ! of the data in the output
  integer :: data_label(limit)
  type(buffer) :: text
  logical, allocatable :: is_given(:)                ! for each name
  integer(int64) :: data_offset(limit)               ! of the variable in these data
  logical :: is_plain(limit)                         ! without bind(c), so that its name for C ends with _
  integer :: foreign(foreign_limit), foreigners      ! the same for data that a file of C defines: only their names in C

contains

  subroutine find_c_data(wanted_name, wanted, given_name, given)       ! after the places of all data are known
    integer, intent(in) :: wanted_name(:), wanted    ! names that C uses with _ at the end, -1: C may use all
    integer, intent(in) :: given_name(:), given      ! of data that files of C define
    integer :: n, entity, s, b, i, label, w_blank
    logical :: is_wanted
    data_count = 0
    foreigners = 0
    allocate (is_given(spelling%count))
    do i = 1, spelling%count
      is_given(i) = .false.
    end do
    do i = 1, given
      is_given(given_name(i)) = .true.
    end do
    call enter_text(spelling, '__BLNK_', w_blank)    ! gfortran calls the common block without a name __BLNK__
    do n = 1, nodes
      if (node(n)%kind /= r_language_binding_spec) cycle
      entity = node(n)%next
      if (entity > 0) then
        if (node(entity)%kind /= r_bind_entity) entity = 0
      end if
      do while (entity > 0)                          ! bind(c) :: x, /b/
        if (token(node(entity)%token)%value == symbol_code('/', ' ')) then
          do b = 1, blocks
            if (block_name(b) /= token(node(entity)%token + 1)%value .or. block_binding(b) == 0) cycle
            if (.not. is_same_binding(n, block_binding(b), block_name(b))) cycle
            call find_label(n, block_name(b), label)
            call add_data(block_first(b), label, .false.)
          end do
        else if (node(entity)%symbol > 0) then
          call add_variable(n, node(entity)%symbol)
        end if
        entity = node(entity)%next
      end do
      do s = 1, symbols_used                         ! integer, bind(c) :: x
        if (symbol(s)%kind /= s_variable .or. .not. symbol(s)%is_saved .or. symbol(s)%token == 0) cycle
        if (statement_of(symbol(s)%token) == statement_of(node(n)%token)) call add_variable(n, s)
      end do
    end do
    do b = 1, blocks
      if (block_binding(b) > 0) cycle
      label = block_name(b)
      if (label == 0) label = w_blank
      call find_plain_name(label, i)
      is_wanted = wanted < 0 .or. i > 0
      do i = 1, wanted
        if (wanted_name(i) == label) is_wanted = .true.
      end do
      if (is_wanted) call add_data(block_first(b), label, .true.)
    end do
  end subroutine find_c_data

  subroutine find_plain_name(label, known)           ! 1: C defines data with this name and _
    integer, intent(in) :: label
    integer, intent(out) :: known
    integer :: name
    call open_buffer(text, 100)
    call put_name(text, spelling, label)
    call put_text(text, '_')
    call enter_name(spelling, text%c(1:text%length), name)
    known = 0
    if (is_known_data(name)) known = 1
  end subroutine find_plain_name

  function is_known_data(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = .false.
    if (name <= size(is_given)) answer = is_given(name)
  end function is_known_data

  subroutine add_variable(n, s)                      ! n: bind(c)
    integer, intent(in) :: n, s
    integer :: label
    if (symbol(s)%argument > 0 .or. symbol(s)%place == 0) return     ! the names in function f(x) result(r) bind(c)
    call find_label(n, symbol(s)%name, label)
    call add_data(s, label, .false.)
  end subroutine add_variable

  subroutine add_data(s, label, has_underscore)
    integer, intent(in) :: s, label
    logical, intent(in) :: has_underscore
    integer :: i, known, name
    integer(int64) :: offset
    do i = 1, data_count
      if (data_label(i) == label .and. (is_plain(i) .eqv. has_underscore)) return    ! the same common block, or bind(c) in both statements
    end do
    do i = 1, foreigners
      if (foreign(i) == label) return
    end do
    if (spelling%first(label + 1) == spelling%first(label)) return
    name = int(symbol(s)%place)
    offset = 0
    if (storage(s)%group > 0) then
      name = group(storage(s)%group)%name
      offset = storage(s)%offset
    end if
    known = 0
    if (has_underscore) call find_plain_name(label, known)
    if (.not. has_underscore .and. is_known_data(label)) known = 1
    if (known == 1) then
      if (foreigners == foreign_limit) call reject(symbol(s)%token, 'too many variables of C')
      foreigners = foreigners + 1
      foreign(foreigners) = label
      call add_foreign_data(name, label, offset, has_underscore)
      return
    end if
    if (data_count == limit) call reject(symbol(s)%token, 'too many variables for C')
    data_count = data_count + 1
    data_label(data_count) = label
    is_plain(data_count) = has_underscore
    data_name(data_count) = name
    data_offset(data_count) = offset
  end subroutine add_data

  ! For an object file of its own: data without a value become memory that all object files share, whichever has the largest one.
  ! Those with values get only their name for C
  subroutine write_commons(list, out, rows)
    type(code_list), intent(in) :: list
    type(buffer), intent(inout) :: out, rows
    integer :: i, k
    logical :: is_common, is_here, is_known
    do i = 1, data_count
      is_common = .false.
      is_here = .false.
      is_known = .false.
      do k = 1, i - 1                                ! bind(c) and the plain name of a common block
        if (data_name(k) == data_name(i)) is_known = .true.
      end do
      if (is_known) cycle
      do k = 1, list%count - 2
        if (list%op(k)%code /= o_data) cycle
        if (list%op(k)%a /= data_name(i)) cycle
        is_here = .true.
        if (list%op(k + 1)%code == o_zeros) is_common = list%op(k + 2)%code == o_end_data
        exit
      end do
      if (data_offset(i) /= 0) call reject(1, 'variable for C in the middle of common memory not supported')
      if (.not. is_here) then                        ! the object file of the module has it
        call put_text(out, '.same ')
        call put_name(out, spelling, data_name(i))
        call put_text(out, ' "')
        call put_label(out, i)
        call put_line(out, '"')
      else if (is_common) then
        call leave_out_data(spelling, data_name(i))
        call put_text(out, '.common ')
        call put_name(out, spelling, data_name(i))
        call put_byte_to(out, 32)
        call put_hexadecimal(out, list%op(k + 1)%n, 0)
        call put_byte_to(out, 32)
        call put_hexadecimal(out, max(list%op(k)%n, 16_int64), 0)
        call put_text(out, ' "')
        call put_label(out, i)
        call put_line(out, '"')
      else
        call put_text(rows, '03 >')
        call put_name(rows, spelling, data_name(i))
        call put_text(rows, ' "')
        call put_label(rows, i)
        call put_line(rows, '" 00')
      end if
    end do
  end subroutine write_commons

  subroutine put_label(out, i)
    type(buffer), intent(inout) :: out
    integer, intent(in) :: i
    call put_name(out, spelling, data_label(i))
    if (is_plain(i)) call put_text(out, '_')
  end subroutine put_label

  ! For the object file: 7 and the start of the data, 8 and their end, 9 and a place in them, whose name begins with 4 bytes more
  subroutine write_c_data(rows)
    type(buffer), intent(inout) :: rows
    integer(int64) :: offset
    integer :: i, k
    if (data_count == 0) return
    call put_line(rows, '07 >data_start')
    call put_line(rows, '00')
    call put_line(rows, '08 >data_end')
    call put_line(rows, '00')
    do i = 1, data_count
      offset = data_offset(i)
      call put_text(rows, '09 >')
      if (distance_behind_data(data_name(i)) >= 0) then
        call put_text(rows, 'data_end')
        offset = offset + distance_behind_data(data_name(i))
      else
        call put_name(rows, spelling, data_name(i))
      end if
      do k = 1, 4
        call put_byte_to(rows, 32)
        call put_hexadecimal(rows, ishft(offset, 8 - 8*k), 2)
      end do
      call put_text(rows, ' "')
      call put_name(rows, spelling, data_label(i))
      if (is_plain(i)) call put_text(rows, '_')
      call put_line(rows, '" 00')
    end do
  end subroutine write_c_data

  subroutine put_line(rows, text)
    type(buffer), intent(inout) :: rows
    character(len=*), intent(in) :: text
    call put_text(rows, text)
    call put_byte_to(rows, 10)
  end subroutine put_line

end module c_data
